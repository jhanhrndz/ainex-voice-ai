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


def _put_text_shadow(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    """Draw crisp anti-aliased text with a subtle 1px dark shadow for legibility over bright scenes."""
    x, y = org
    cv2.putText(img, text, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (10, 10, 10), thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _build_depth_heatmap_panel(
    depth_map: Optional[np.ndarray],
    target_h: int,
    panel_w: int = 240,
    max_range_m: float = 2.0,
) -> np.ndarray:
    """
    Render a didactic vertical side panel (`240x480`) showing:
    - Live raw 3D metric depth heatmap (`TURBO`, includes floor) in exact 4:3 aspect ratio
    - Calibrated horizontal colorbar (`0.2m` near/warm -> `2.0m` far/cool)
    - Legend explaining obstacle distance colors & `LIBRE` / `>2m` semantics on the main camera view
    """
    panel = np.full((target_h, panel_w, 3), 24, dtype=np.uint8)
    cv2.putText(
        panel,
        "PROFUNDIDAD 3D",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "Vista bruta (incluye piso)",
        (12, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (170, 185, 200),
        1,
        cv2.LINE_AA,
    )

    map_x0 = 12
    map_w = panel_w - 24  # 216 px
    map_top = 48
    map_h = min(162, max(110, target_h - 318))  # 216x162 preserves 4:3 aspect ratio (280x210)

    if depth_map is not None and depth_map.size > 0:
        clipped = np.clip(depth_map.astype(np.float32), 0.15, max_range_m)
        # Invert so close surfaces = warm red/orange, far space = cool blue
        closeness = 1.0 - (clipped - 0.15) / max(0.05, max_range_m - 0.15)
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
            (map_x0 + 28, map_top + map_h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (150, 150, 150),
            1,
            cv2.LINE_AA,
        )

    # Calibrated horizontal TURBO colorbar (left=near/warm 0.2m -> right=far/cool 2.0m)
    bar_top = map_top + map_h + 8
    bar_h = 12
    grad = np.linspace(255, 0, map_w, dtype=np.uint8)[None, :]
    bar_img = cv2.applyColorMap(np.repeat(grad, bar_h, axis=0), cv2.COLORMAP_TURBO)
    panel[bar_top : bar_top + bar_h, map_x0 : map_x0 + map_w] = bar_img
    cv2.rectangle(panel, (map_x0, bar_top), (map_x0 + map_w, bar_top + bar_h), (85, 85, 85), 1)

    scale_y = bar_top + bar_h + 14
    cv2.putText(panel, "0.2m", (map_x0, scale_y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (170, 195, 255), 1, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"{max_range_m * 0.5:.1f}m",
        (map_x0 + map_w // 2 - 14, scale_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (200, 220, 200),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"{max_range_m:.1f}m",
        (map_x0 + map_w - 30, scale_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (255, 190, 140),
        1,
        cv2.LINE_AA,
    )

    div1_y = scale_y + 12
    cv2.line(panel, (12, div1_y), (panel_w - 12, div1_y), (65, 65, 65), 1)

    # Legend for filtered obstacle overlay (left camera view)
    ly = div1_y + 20
    cv2.putText(panel, "OBSTACULOS (sin piso):", (12, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 220, 255), 1, cv2.LINE_AA)
    ly += 22
    legend = [
        ((0, 0, 235), "< 0.65m (Peligro / Giro)"),
        ((0, 185, 255), "0.65 - 1.10m (Evadir)"),
        ((0, 210, 75), ">= 1.10m (Despejado)"),
        ((70, 190, 100), "LIBRE / >2m = sin obs."),
    ]
    for color, text in legend:
        cv2.rectangle(panel, (12, ly - 10), (23, ly + 1), color, -1)
        cv2.putText(panel, text, (30, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 220, 220), 1, cv2.LINE_AA)
        ly += 21

    div2_y = ly + 2
    cv2.line(panel, (12, div2_y), (panel_w - 12, div2_y), (65, 65, 65), 1)

    ky = div2_y + 20
    cv2.putText(panel, "Controles HUD:", (12, ky), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 210, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, "[h] Mostrar/ocultar mapa", (12, ky + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(panel, "[q] Cerrar solo ventana", (12, ky + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (200, 200, 200), 1, cv2.LINE_AA)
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
        clear_thresh_m = max_r - 0.05

        for band_idx, (ya, yb) in enumerate(((y0, y1), (y1, y2))):
            for s in range(8):
                img_col = 7 - s
                x0, x1 = int(col_edges[img_col]), int(col_edges[img_col + 1])
                dist_m = float(telemetry.sectors[band_idx * 8 + s] * max_r)
                is_clear_saturated = dist_m >= clear_thresh_m

                if is_clear_saturated:
                    color = (70, 195, 95)
                    thickness = 1
                    label = f">{max_r:.0f}m" if band_idx == 0 else "LIBRE"
                    font_scale = 0.39 if band_idx == 1 else 0.42
                elif dist_m < 0.65:
                    color = (0, 0, 235)
                    thickness = 2
                    label = f"{dist_m:.2f}m"
                    font_scale = 0.43
                elif dist_m < 1.10:
                    color = (0, 185, 255)
                    thickness = 2
                    label = f"{dist_m:.2f}m"
                    font_scale = 0.43
                else:
                    color = (0, 210, 75)
                    thickness = 1
                    label = f"{dist_m:.2f}m"
                    font_scale = 0.42

                cv2.rectangle(vis, (x0, ya), (x1, yb), color, thickness)
                text_w = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0]
                tx = x0 + max(3, ((x1 - x0) - text_w) // 2)
                ty = (ya + yb) // 2 + 5
                _put_text_shadow(vis, label, (tx, ty), font_scale, color, thickness=1)

        fps_str = f" | HUD:{hud_fps:.0f}fps" if hud_fps > 0.5 else ""
        min_str = f">{max_r:.1f}m" if telemetry.min_dist_m >= clear_thresh_m else f"{telemetry.min_dist_m:.2f}m"
        banner = (
            f"{telemetry.mode_label} | {telemetry.state} | Min={min_str} | "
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
