"""
Decoupled Real-Time Exploration HUD (`ExploreHUD`) for AiNex Nelson (Simulation & Physical).

Architecture & Win32/OpenCV Thread Safety:
- Runs a single dedicated GUI thread that owns `cv2.namedWindow`, `cv2.imshow`, `cv2.waitKey`,
  and `cv2.destroyWindow` (preventing Win32 UI hangs or voice-thread blocking).
- Decouples visual rendering (~20-25 FPS directly from `LatestHttpFrameReader`) from depth/PPO
  inference so live video stays silky smooth even when running on CPU fallback.
- Draws:
  1. Main 640x480 RGB camera stream with 16-sector metric overlay (Red <0.65m, Yellow <1.10m, Green >=1.10m)
  2. Top telemetry bar (`EXPLORA` / `DRY-RUN`, state, MinDist, Cmd, inference latency, active CUDA/CPU provider)
  3. Optional side panel (`260x480`) displaying the live metric depth heatmap (`TURBO` colormap)
     + distance legend (toggleable at any time by pressing `h`, or via `show_heatmap=False`).
- Pressing `q` closes only the HUD window without interrupting exploration or voice control.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class HudTelemetry:
    """Latest perception & controller snapshot shared from the exploration thread to the HUD thread."""

    sectors: np.ndarray
    state: str = "CRUISE"
    cmd_vx: float = 0.0
    cmd_w: float = 0.0
    min_dist_m: float = 2.0
    latency_ms: float = 0.0
    floor_scale: float = 0.0
    provider: str = "CPU"
    backend: str = "depth_anything_metric"
    depth_map: Optional[np.ndarray] = None
    mode_label: str = "EXPLORA"
    max_range_m: float = 2.0
    updated_ts: float = 0.0


def _build_depth_heatmap_panel(
    depth_map: Optional[np.ndarray],
    target_h: int,
    panel_w: int = 240,
    max_range_m: float = 2.0,
) -> np.ndarray:
    """Render a compact vertical side panel with a live metric depth colormap (near=warm/red, far=blue)."""
    panel = np.full((target_h, panel_w, 3), 24, dtype=np.uint8)
    cv2.putText(
        panel,
        "MAPA PROFUNDIDAD",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )

    map_top = 38
    map_h = min(220, max(120, target_h - 140))
    map_w = panel_w - 24
    map_x0 = 12

    if depth_map is not None and depth_map.size > 0:
        clipped = np.clip(depth_map.astype(np.float32), 0.15, max_range_m)
        # Invert so close obstacles = bright warm/red, far clear space = cool dark blue
        closeness = (1.0 - (clipped - 0.15) / max(0.05, max_range_m - 0.15))
        u8 = np.clip(closeness * 255.0, 0.0, 255.0).astype(np.uint8)
        colored = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
        resized = cv2.resize(colored, (map_w, map_h), interpolation=cv2.INTER_LINEAR)
        panel[map_top : map_top + map_h, map_x0 : map_x0 + map_w] = resized
        cv2.rectangle(panel, (map_x0, map_top), (map_x0 + map_w, map_top + map_h), (90, 90, 90), 1)
    else:
        cv2.rectangle(panel, (map_x0, map_top), (map_x0 + map_w, map_top + map_h), (70, 70, 70), 1)
        cv2.putText(
            panel,
            "Esperando depth...",
            (map_x0 + 24, map_top + map_h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (150, 150, 150),
            1,
            cv2.LINE_AA,
        )

    # Compact color legend & key hints
    ly = map_top + map_h + 26
    legend = [
        ((0, 0, 230), "Rojo: < 0.65 m (PIVOT)"),
        ((0, 180, 255), "Amarillo: 0.65 - 1.10 m"),
        ((0, 200, 70), "Verde: >= 1.10 m (LIBRE)"),
    ]
    for color, text in legend:
        cv2.rectangle(panel, (12, ly - 10), (24, ly + 2), color, -1)
        cv2.putText(panel, text, (32, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
        ly += 22

    ly += 10
    cv2.putText(panel, "Teclas HUD:", (12, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 210, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, "  [h] Mostrar/ocultar mapa", (12, ly + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(panel, "  [q] Cerrar solo ventana", (12, ly + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1, cv2.LINE_AA)
    return panel


def render_hud_frame(
    rgb: np.ndarray,
    telemetry: Optional[HudTelemetry] = None,
    show_heatmap: bool = True,
    hud_fps: float = 0.0,
    footer_text: str = "Di 'Nelson, para' para detener | [h] mapa | [q] ocultar HUD",
) -> np.ndarray:
    """
    Pure rendering helper producing a BGR HUD image (usable both by ExploreHUD and Dry-Run CLI).
    """
    vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if vis.shape[1] != 640 or vis.shape[0] != 480:
        vis = cv2.resize(vis, (640, 480), interpolation=cv2.INTER_LINEAR)
    h, w = vis.shape[:2]

    if telemetry is not None and telemetry.sectors is not None and len(telemetry.sectors) == 16:
        y0, y1, y2 = int(h * 0.22), int(h * 0.56), int(h * 0.88)
        col_edges = np.linspace(0, w, 9, dtype=np.int32)
        max_r = float(telemetry.max_range_m)

        for band_idx, (ya, yb) in enumerate(((y0, y1), (y1, y2))):
            for s in range(8):
                img_col = 7 - s
                x0, x1 = int(col_edges[img_col]), int(col_edges[img_col + 1])
                dist_m = float(telemetry.sectors[band_idx * 8 + s] * max_r)
                if dist_m < 0.65:
                    color = (0, 0, 230)
                elif dist_m < 1.10:
                    color = (0, 180, 255)
                else:
                    color = (0, 200, 70)
                cv2.rectangle(vis, (x0, ya), (x1, yb), color, 1)
                cv2.putText(
                    vis,
                    f"{dist_m:.2f}",
                    (x0 + 4, (ya + yb) // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        fps_str = f" | HUD:{hud_fps:.0f}fps" if hud_fps > 0.5 else ""
        banner = (
            f"{telemetry.mode_label} | {telemetry.state} | Min={telemetry.min_dist_m:.2f}m | "
            f"Cmd=({telemetry.cmd_vx:+.2f},{telemetry.cmd_w:+.2f}) | "
            f"{telemetry.latency_ms:.0f}ms[{telemetry.provider}]{fps_str}"
        )
    else:
        banner = "EXPLORA | Esperando primera inferencia de profundidad..."

    cv2.rectangle(vis, (0, 0), (w, 30), (18, 18, 18), -1)
    cv2.putText(vis, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(vis, (0, h - 24), (w, h), (18, 18, 18), -1)
    cv2.putText(vis, footer_text, (8, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1, cv2.LINE_AA)

    if show_heatmap:
        dm = telemetry.depth_map if telemetry is not None else None
        max_r = telemetry.max_range_m if telemetry is not None else 2.0
        panel = _build_depth_heatmap_panel(dm, target_h=h, panel_w=240, max_range_m=max_r)
        vis = np.hstack([vis, panel])

    return vis


class ExploreHUD:
    """
    Non-blocking, decoupled OpenCV HUD running on its own dedicated GUI thread (~25 FPS).

    Pulls live RGB frames directly from `frame_reader` (smooth video) and overlays the latest
    `HudTelemetry` pushed by the RL exploration thread.
    """

    def __init__(
        self,
        frame_reader,
        window_name: str = "AiNex Nelson - Vision Autonoma (Tarea 3)",
        show_heatmap: bool = True,
        target_fps: float = 25.0,
        footer_text: str = "Di 'Nelson, para' para detener | [h] mapa | [q] ocultar HUD",
    ) -> None:
        self._reader = frame_reader
        self.window_name = window_name
        self.show_heatmap = bool(show_heatmap)
        self.target_period = 1.0 / max(5.0, float(target_fps))
        self.footer_text = footer_text

        self._lock = threading.Lock()
        self._telemetry: Optional[HudTelemetry] = None
        self._stop_event = threading.Event()
        self._closed_by_user = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    @property
    def closed_by_user(self) -> bool:
        return self._closed_by_user.is_set()

    def update_telemetry(self, telemetry: HudTelemetry) -> None:
        """Thread-safe publish of the newest perception + FSM telemetry snapshot."""
        with self._lock:
            self._telemetry = telemetry

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._closed_by_user.clear()
        self._thread = threading.Thread(target=self._gui_loop, daemon=True, name="ExploreHUD")
        self._thread.start()

    def stop(self, timeout_s: float = 1.5) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        self._thread = None

    def _gui_loop(self) -> None:
        window_created = False
        fps_ema = 0.0
        last_draw_t = time.perf_counter()

        try:
            cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
            window_created = True
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                rgb, _ = self._reader.get_latest_frame()
                if rgb is not None:
                    with self._lock:
                        telem = self._telemetry
                    dt = max(1e-3, t0 - last_draw_t)
                    last_draw_t = t0
                    inst_fps = 1.0 / dt
                    fps_ema = inst_fps if fps_ema <= 0.1 else (0.85 * fps_ema + 0.15 * inst_fps)

                    canvas = render_hud_frame(
                        rgb=rgb,
                        telemetry=telem,
                        show_heatmap=self.show_heatmap,
                        hud_fps=fps_ema,
                        footer_text=self.footer_text,
                    )
                    cv2.imshow(self.window_name, canvas)

                wait_ms = max(1, int(self.target_period * 1000.0))
                key = cv2.waitKey(wait_ms) & 0xFF
                if key == ord("q"):
                    self._closed_by_user.set()
                    break
                elif key == ord("h"):
                    self.show_heatmap = not self.show_heatmap
                # Detect if user closed the window via the top-right 'X' button
                try:
                    if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                        self._closed_by_user.set()
                        break
                except Exception:
                    break
        except Exception:
            # Headless / missing GUI display environments fail gracefully without disrupting control
            pass
        finally:
            if window_created:
                try:
                    cv2.destroyWindow(self.window_name)
                    cv2.waitKey(1)
                except Exception:
                    pass
