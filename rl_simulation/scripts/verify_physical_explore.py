#!/usr/bin/env python3
"""
Zero-Motion Dry-Run Diagnostic & Calibration Tool for Physical AiNex Nelson (Task 3).

Connects to Nelson's real TCP socket (port 9000) and HTTP camera (port 8080) WITHOUT
sending any walking/vel commands to his legs:
1. Sends only `parar`, `servo_centro`, `servo_explora` (-17 deg tilt).
2. Verifies HTTP camera reachability (/snapshot or MJPEG /stream), resolution, and FPS.
3. Runs `DepthPerceptionBridge` + `ExploreSim2RealController` live and reports:
   - 8 upper + 8 lower metric obstacle sectors (right-to-left, meters)
   - `MinDist`, active floor-anchor scale, inference latency (ms), and simulated FSM decision
4. Optional `--show-hud` displays a live OpenCV HUD with sector overlay for tape-measure
   calibration (e.g. placing a real box/chair at 0.50 m and 1.00 m).
5. Optional `--test-head-scan` sweeps servo 23 (LEFT -> RIGHT -> CENTER) to validate real
   lateral clearance readings without moving the robot's legs.
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rl_simulation.perception.depth_bridge import DepthPerceptionBridge, LatestHttpFrameReader
from rl_simulation.perception.explore_controller import ExploreSim2RealController
from rl_simulation.perception.explore_hud import ExploreHUD, HudTelemetry


def _send_tcp_safe(ip: str, port: int, command: str, timeout_s: float = 2.0) -> bool:
    try:
        with socket.create_connection((ip, port), timeout=timeout_s) as sock:
            sock.sendall((command.strip() + "\n").encode("utf-8"))
        return True
    except OSError as exc:
        print(f"[ERROR] TCP {ip}:{port} ('{command}'): {exc}")
        return False


def run_dry_run(
    robot_ip: str,
    tcp_port: int,
    camera_port: int,
    camera_topic: str,
    backend: str,
    duration_s: float,
    show_hud: bool,
    test_head_scan: bool,
    skip_tcp: bool,
    device: str = "auto",
    show_heatmap: bool = True,
) -> int:
    print("====================================================================")
    print("  AiNex Nelson - Diagnóstico & Calibración DRY-RUN (SIN MOVIMIENTO) ")
    print("====================================================================")
    print(f"Robot TCP     : {robot_ip}:{tcp_port} ({'OMITIDO' if skip_tcp else 'SOLO parar + cabeza'})")
    print(f"Cámara HTTP   : http://{robot_ip}:{camera_port} (topic={camera_topic})")
    print(f"Depth Backend : {backend} (device={device})")
    print(f"DEPTH_SCALE   : {os.environ.get('DEPTH_SCALE_FACTOR', '1.0')}")
    print(f"TILT_DEG      : {os.environ.get('DEPTH_CAMERA_TILT_DEG', '-26.8 (default)')}")
    print("====================================================================\n")

    if not skip_tcp:
        print("[1/3] Verificando enlace TCP y posicionando cabeza en modo exploración (servo_explora)...")
        if not _send_tcp_safe(robot_ip, tcp_port, "parar"):
            print("❌ No se pudo conectar al puerto TCP 9000 de Nelson. Verifica nelson_control.service.")
            return 1
        _send_tcp_safe(robot_ip, tcp_port, "servo_centro")
        time.sleep(1.25)
        _send_tcp_safe(robot_ip, tcp_port, "servo_explora")
        time.sleep(1.15)
        print("✅ TCP OK. Cabeza en posición de exploración suave (pulso 480). Piernas detenidas.\n")

    print(f"[2/3] Cargando DepthPerceptionBridge ({device}) + ExploreSim2RealController...")
    bridge = DepthPerceptionBridge(backend=backend, device=device, lazy_load=False)
    ctrl = ExploreSim2RealController(require_policy=True)
    bridge.reset()
    ctrl.reset()
    print(f"      Provider activo: {bridge.active_provider}")

    reader = LatestHttpFrameReader(
        host=robot_ip,
        port=camera_port,
        poll_hz=20.0,
        timeout_s=1.2,
        camera_topic=camera_topic,
    )
    reader.start()

    hud: Optional[ExploreHUD] = None
    if show_hud:
        hud = ExploreHUD(
            frame_reader=reader,
            window_name="AiNex Nelson - Calibracion DRY-RUN (Tarea 3)",
            show_heatmap=show_heatmap,
            target_fps=25.0,
            footer_text="DRY-RUN (piernas bloqueadas) | [h] mapa profundidad | [q] salir",
        )
        hud.start()

    try:
        print("[3/3] Esperando primer frame HTTP de la cámara real...")
        rgb: Optional[np.ndarray] = None
        t_wait = time.perf_counter()
        while (time.perf_counter() - t_wait) < 5.0:
            rgb, ts = reader.get_latest_frame()
            if rgb is not None:
                break
            time.sleep(0.1)

        if rgb is None:
            print(f"❌ No se recibieron frames de http://{robot_ip}:{camera_port} en 5.0 s.")
            print("   Verifica que web_video_server esté activo en la Raspberry Pi.")
            return 2

        print(f"✅ Video activo: {rgb.shape[1]}x{rgb.shape[0]} desde {reader.active_endpoint}\n")

        if test_head_scan and not skip_tcp:
            print("👀 [PRUEBA HEAD_SCAN SUAVE SIN CAMINAR] Escaneando IZQUIERDA -> DERECHA -> CENTRO...")
            _send_tcp_safe(robot_ip, tcp_port, "servo_izquierda")
            time.sleep(1.5)
            rgb_l, _ = reader.get_latest_frame()
            l_clr = bridge.estimate_static_clearance(rgb_l, lateral_scan=True) if rgb_l is not None else 0.0
            _send_tcp_safe(robot_ip, tcp_port, "servo_derecha")
            time.sleep(2.2)
            rgb_r, _ = reader.get_latest_frame()
            r_clr = bridge.estimate_static_clearance(rgb_r, lateral_scan=True) if rgb_r is not None else 0.0
            _send_tcp_safe(robot_ip, tcp_port, "servo_centro")
            time.sleep(1.4)
            _send_tcp_safe(robot_ip, tcp_port, "servo_explora")
            time.sleep(1.1)
            lado = "IZQUIERDA" if l_clr >= r_clr else "DERECHA"
            print(f"🧭 [RESULTADO HEAD_SCAN] Izq={l_clr:.2f}m | Der={r_clr:.2f}m → Elegiría: {lado}\n")
            bridge.reset()

        print("📡 Midiendo profundidad en vivo (NINGÚN comando 'vel' se envía al robot)...")
        print("   Tip: coloca una caja/silla a 1.00 m y a 0.50 m para validar MinDist.\n")

        t_start = time.perf_counter()
        frames_ok = 0
        last_print = 0.0
        while duration_s <= 0.0 or (time.perf_counter() - t_start) < duration_s:
            if hud is not None and hud.closed_by_user:
                break

            rgb, ts = reader.get_latest_frame()
            if rgb is None:
                time.sleep(0.05)
                continue

            age_s = time.perf_counter() - ts
            need_map = bool(hud is not None and hud.is_running and hud.show_heatmap)
            res = bridge.process_frame(rgb, return_depth_map=need_map)
            ecmd = ctrl.compute_command(res.sectors, deterministic=True)
            frames_ok += 1

            if hud is not None and hud.is_running:
                hud.update_telemetry(
                    HudTelemetry(
                        sectors=res.sectors,
                        state=ecmd.state,
                        cmd_vx=float(ecmd.cmd[0]),
                        cmd_w=float(ecmd.cmd[2]),
                        min_dist_m=ecmd.min_distance_m,
                        latency_ms=res.latency_ms,
                        floor_scale=bridge._last_floor_scale,
                        provider=bridge.active_provider,
                        backend=bridge.backend,
                        depth_map=res.depth_map,
                        mode_label="DRY-RUN",
                        max_range_m=bridge.max_range_m,
                        updated_ts=time.perf_counter(),
                    )
                )

            now = time.perf_counter()
            if (now - last_print) >= 0.5:
                ru = np.round(res.sectors[0:8] * bridge.max_range_m, 2)
                rl = np.round(res.sectors[8:16] * bridge.max_range_m, 2)
                print(
                    f"[DRY-RUN | {ecmd.state:9s}] MinDist={ecmd.min_distance_m:.2f}m | "
                    f"Depth={res.latency_ms:4.0f}ms[{bridge.active_provider}] | Age={age_s*1000:3.0f}ms | "
                    f"Scale={bridge._last_floor_scale:.3f} | WouldSend='{ecmd.to_tcp_line()}'"
                )
                print(f"   Upper (R->L): {ru.tolist()}")
                print(f"   Lower (R->L): {rl.tolist()}")
                last_print = now

            if not show_hud:
                time.sleep(0.05)

        elapsed = max(1e-3, time.perf_counter() - t_start)
        print(f"\n✅ DRY-RUN finalizado ({frames_ok} frames procesados, {frames_ok / elapsed:.1f} FPS inferencia).")
        return 0
    except KeyboardInterrupt:
        print("\n⏹️ Diagnóstico detenido por el usuario.")
        return 0
    finally:
        if hud is not None:
            hud.stop()
        reader.stop()
        bridge.close()
        if not skip_tcp:
            _send_tcp_safe(robot_ip, tcp_port, "parar")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Diagnóstico y calibración DRY-RUN (sin mover piernas) para Nelson físico."
    )
    p.add_argument("--ip", default=os.environ.get("ROBOT_IP", "192.168.149.1"), help="IP del robot Nelson")
    p.add_argument("--port", type=int, default=int(os.environ.get("ROBOT_PORT", "9000")), help="Puerto TCP (9000)")
    p.add_argument("--camera-port", type=int, default=int(os.environ.get("CAMERA_PORT", "8080")), help="Puerto HTTP cámara (8080)")
    p.add_argument("--camera-topic", default=os.environ.get("CAMERA_TOPIC", "/camera/image_raw"), help="Tópico ROS de cámara")
    p.add_argument(
        "--backend",
        default=os.environ.get("DEPTH_BACKEND", "depth_anything_metric"),
        choices=("depth_anything_metric", "depth_anything_relative", "midas_orion"),
        help="Modelo de profundidad monocular ONNX",
    )
    p.add_argument(
        "--device",
        default=os.environ.get("DEPTH_DEVICE", "auto"),
        choices=("auto", "cuda", "cpu"),
        help="Dispositivo de inferencia ONNX (auto=CUDA->CPU, cuda, cpu)",
    )
    p.add_argument("--duration", type=float, default=0.0, help="Duración en segundos (0 = infinito hasta 'q'/Ctrl+C)")
    p.add_argument("--show-hud", action="store_true", help="Mostrar ventana OpenCV en vivo con los 16 sectores")
    p.add_argument("--no-heatmap", action="store_true", help="Iniciar el HUD sin panel lateral de mapa de profundidad")
    p.add_argument("--test-head-scan", action="store_true", help="Probar escaneo de cabeza izq/der sin mover piernas")
    p.add_argument("--skip-tcp", action="store_true", help="No enviar comandos TCP (solo probar cámara + profundidad)")
    return p


def main() -> int:
    args = build_parser().parse_args()
    return run_dry_run(
        robot_ip=args.ip,
        tcp_port=args.port,
        camera_port=args.camera_port,
        camera_topic=args.camera_topic,
        backend=args.backend,
        duration_s=args.duration,
        show_hud=args.show_hud,
        test_head_scan=args.test_head_scan,
        skip_tcp=args.skip_tcp,
        device=args.device,
        show_heatmap=not args.no_heatmap,
    )


if __name__ == "__main__":
    raise SystemExit(main())
