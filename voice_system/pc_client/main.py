import os
import sys
import time
import queue
import threading
import warnings

# Inyectar paths de NVIDIA antes de cargar cualquier otra librería (Torch/Whisper)
_candidate_bases = [
    sys.prefix,
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'venv')),
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'sim_mujoco', '.venv')),
]
for _base in _candidate_bases:
    for _pkg in ('cublas', 'cudnn', 'cuda_nvrtc', 'cuda_runtime'):
        _bin_dir = os.path.join(_base, 'Lib', 'site-packages', 'nvidia', _pkg, 'bin')
        if os.path.isdir(_bin_dir):
            if hasattr(os, 'add_dll_directory'):
                try:
                    os.add_dll_directory(_bin_dir)
                except (AttributeError, OSError):
                    pass
            if _bin_dir not in os.environ.get('PATH', ''):
                os.environ['PATH'] = _bin_dir + ';' + os.environ.get('PATH', '')

warnings.filterwarnings("ignore")

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from config.settings import (
    CAMERA_PORT,
    CAMERA_TOPIC,
    DEPTH_BACKEND,
    DEPTH_DEVICE,
    DIR_IP,
    EXPLORE_HUD_HEATMAP,
    EXPLORE_SHOW_HUD,
    MAX_ANTIGUEDAD_SEGMENTO_SEG,
    MAX_FRAME_AGE_S,
    NOMBRE_ROBOT,
    ROBOT_BACKEND,
    TIEMPO_INACTIVIDAD_MAX,
)
from config.intents import COMANDO_SOCKET
from core.audio_capture import AudioCapture
from core.stt_engine import STTEngine
from core.nlp_engine import NLPEngine
from core.tts_engine import TTSEngine
from llm.ollama_client import OllamaClient
from robot.robot_client import RobotClient
from robot.vision import RobotVision
from core.vigilancia_facial_yunet import ejecutar_ronda_vigilancia_yunet

# Control global
app_activa = True
comando_cola = queue.Queue()
segmentos_pendientes = queue.Queue()
modo_exploracion_evento = threading.Event()
detener_evento = threading.Event()
vigilancia_en_curso = threading.Event()
cancelar_vigilancia_evento = threading.Event()
ultimo_tiempo_comando = time.time()

# Instanciar motores
robot_client = RobotClient()
vision_client = RobotVision(robot_client)
tts = TTSEngine()
stt = STTEngine()
nlp = NLPEngine()
llm = OllamaClient()
audio_capture = AudioCapture(segmentos_pendientes)

def procesar_audio_capturado(audio_bytes):
    texto, motor_usado = stt.transcribir_audio(audio_bytes)
    if not texto:
        print("🙉 [Descartado: silencio o baja confianza]")
        return

    print(f"🎙️ [AUDIO ESCUCHADO vía {motor_usado}]: \"{texto}\"")
    texto_norm = nlp.normalizar_texto(texto)

    tiene_wake, palabra_wake = nlp.contiene_wake_word(texto_norm)
    if not tiene_wake:
        print(f"🙉 [Ignorado, sin wake word '{NOMBRE_ROBOT}']: \"{texto}\"")
        return

    # Si la vigilancia facial estaba en curso, cancelarla de inmediato para priorizar la voz
    if vigilancia_en_curso.is_set():
        cancelar_vigilancia_evento.set()

    texto_comando = nlp.quitar_wake_word(texto_norm, palabra_wake)

    if nlp.es_orden_de_parar(texto_comando):
        print("🛑 [ORDEN DE PARADA INMEDIATA] Deteniendo robot...")
        cancelar_vigilancia_evento.set()
        modo_exploracion_evento.clear()
        detener_evento.set()
        robot_client.enviar_comando("parar")
        robot_client.centrar_cabeza(forzar=True)
        return

    intent_id, score, ambiguo = nlp.clasificar_intencion(texto_comando)

    if intent_id is None:
        print(f"❓ [Sin intención reconocida] (mejor score: {score:.1f}) texto: \"{texto_comando}\"")
        tts.speak("No entendí ese comando, ¿puedes repetirlo?")
        return

    if ambiguo:
        print(f"⚠️ [Comando ambiguo] intent candidato: {intent_id} (score {score:.1f})")
        tts.speak("No estoy seguro de tu comando, ¿puedes repetirlo?")
        return

    print(f"✨ [INTENCIÓN ACEPTADA]: {intent_id} (score {score:.1f})")
    comando_cola.put(intent_id)

def hilo_procesamiento_voz():
    while app_activa:
        try:
            audio_bytes, timestamp_captura = segmentos_pendientes.get(timeout=0.5)
        except queue.Empty:
            continue

        antiguedad = time.time() - timestamp_captura
        if antiguedad > MAX_ANTIGUEDAD_SEGMENTO_SEG:
            print(f"🗑️ [Descartado por antigüedad] segmento de hace {antiguedad:.1f}s")
            continue

        procesar_audio_capturado(audio_bytes)

def _espera_interrumpible(duracion_s):
    """Espera duracion_s en tramos cortos, saliendo inmediatamente si se ordena parar."""
    fin = time.monotonic() + max(0.0, float(duracion_s))
    while time.monotonic() < fin:
        if not modo_exploracion_evento.is_set() or detener_evento.is_set():
            return False
        time.sleep(min(0.05, max(0.0, fin - time.monotonic())))
    return True


def _ejecutar_escaneo_cabeza(reader, depth_bridge, explore_ctrl):
    """
    Escaneo humanoide pausado (~3.5 s) con el servo 23 (izquierda -> derecha -> centro)
    compensando el pitch lateral (-21.9°) para encontrar la salida más abierta cuando
    el frente lleva >6.5 s bloqueado.
    """
    print("👀 [EXPLORA RL] Obstáculo persistente (>6.5s): escaneando izquierda y derecha...")
    robot_client.enviar_comando("parar")
    if not _espera_interrumpible(0.35):
        return False

    def _medir_despeje():
        lecturas = []
        for _ in range(2):
            rgb, _ = reader.get_latest_frame()
            if rgb is not None:
                lecturas.append(depth_bridge.estimate_static_clearance(rgb, lateral_scan=True))
            if not _espera_interrumpible(0.15):
                return None
        return float(sum(lecturas) / len(lecturas)) if lecturas else 0.5

    extra_fisico_izq = 0.60 if ROBOT_BACKEND == "physical" else 0.0
    extra_fisico_der = 0.85 if ROBOT_BACKEND == "physical" else 0.0
    extra_fisico_centro = 0.55 if ROBOT_BACKEND == "physical" else 0.0

    # 1. Mirar a la izquierda (mover_camara ya espera 0.70s + margen suave para servo físico 1100ms)
    robot_client.mover_camara("izquierda")
    if not _espera_interrumpible(0.25 + extra_fisico_izq):
        return False
    left_clear = _medir_despeje()
    if left_clear is None:
        return False

    # 2. Mirar a la derecha (recorrido completo de 500 pulsos -> servo físico suave 1800ms)
    robot_client.mover_camara("derecha")
    if not _espera_interrumpible(0.60 + extra_fisico_der):
        return False
    right_clear = _medir_despeje()
    if right_clear is None:
        return False

    # 3. Volver al centro manteniendo inclinación de exploración
    robot_client.mover_camara("centro")
    if not _espera_interrumpible(extra_fisico_centro):
        return False
    robot_client.inclinar_camara("explora")
    if not _espera_interrumpible(0.20 + (0.45 if ROBOT_BACKEND == "physical" else 0.0)):
        return False

    depth_bridge.reset()
    chosen = explore_ctrl.apply_head_scan_result(left_clear, right_clear)
    lado = "IZQUIERDA" if chosen > 0 else "DERECHA"
    nota = " (continuando giro anti-bucle)" if getattr(explore_ctrl, "_last_scan_kept_dir", False) else ""
    print(f"🧭 [ESCANEO CABEZA] Izq={left_clear:.2f}m | Der={right_clear:.2f}m → Salida elegida: {lado}{nota}")
    return True


def hilo_exploracion():
    """
    Exploración autónoma Sim-to-Real mediante visión monocular (ONNX CUDA/CPU + mediana 3 frames),
    HUD OpenCV desacoplado (~25 FPS) y máquina de estados CRUISE -> YIELD -> EVADE/PIVOT -> HEAD_SCAN + Residual PPO.
    Sin fallback a Ollama VLM.
    """
    print(f"🚀 [EXPLORACIÓN RL] Iniciando pipeline Sim-to-Real (DepthBackend='{DEPTH_BACKEND}', Device='{DEPTH_DEVICE}')...")
    # Garantizar VRAM limpia si Ollama quedó cargado tras un 'describe' previo
    try:
        llm.descargar_modelo(timeout=1.0)
    except Exception:
        pass

    try:
        from rl_simulation.perception.depth_bridge import DepthPerceptionBridge, LatestHttpFrameReader
        from rl_simulation.perception.explore_controller import ExploreSim2RealController
        from rl_simulation.perception.explore_hud import ExploreHUD, HudTelemetry

        depth_bridge = DepthPerceptionBridge(
            backend=DEPTH_BACKEND,
            device=DEPTH_DEVICE,
            lazy_load=False,
        )
        explore_ctrl = ExploreSim2RealController(require_policy=True)
    except Exception as exc:
        print(f"❌ [EXPLORACIÓN RL] No se pudo inicializar el modelo de profundidad/RL: {exc}")
        tts.speak("No pude iniciar el modo de exploración autónoma por un error al cargar el modelo.")
        modo_exploracion_evento.clear()
        return

    print(
        f"✅ [EXPLORACIÓN RL] Percepción activa en {depth_bridge.active_provider} "
        f"(HUD={'ON' if EXPLORE_SHOW_HUD else 'OFF'}, Heatmap={'ON' if EXPLORE_HUD_HEATMAP else 'OFF'})"
    )

    # Inclinar cámara al ángulo de exploración calibrado para alinear el enmascaramiento de piso
    robot_client.mover_camara("centro")
    robot_client.inclinar_camara("explora")
    depth_bridge.reset()
    explore_ctrl.reset()

    reader = LatestHttpFrameReader(
        host=DIR_IP,
        port=CAMERA_PORT,
        poll_hz=20.0,
        timeout_s=0.8,
        camera_topic=CAMERA_TOPIC,
    )
    reader.start()

    hud = None
    if EXPLORE_SHOW_HUD:
        hud = ExploreHUD(
            frame_reader=reader,
            show_heatmap=EXPLORE_HUD_HEATMAP,
            target_fps=25.0,
        )
        hud.start()

    time.sleep(0.25)  # Esperar a que la cámara estabilice tras el tilt

    try:
        # 10 Hz nominales en GPU (CUDA/DML), ~7 Hz en fallback CPU para dejar margen al sistema
        control_period = 0.10 if depth_bridge.active_provider in ("CUDA", "DML") else 0.14
        step_log_counter = 0
        en_pausa_yield = False
        en_pausa_camara = False
        while modo_exploracion_evento.is_set() and not detener_evento.is_set():
            t0 = time.perf_counter()
            rgb, ts = reader.get_latest_frame()
            frame_age_s = (t0 - ts) if (rgb is not None and ts > 0.0) else float("inf")
            if rgb is None or frame_age_s > MAX_FRAME_AGE_S:
                if not en_pausa_camara:
                    print(
                        f"⚠️ [EXPLORA RL] Cámara sin frames frescos (>{MAX_FRAME_AGE_S:.1f}s) "
                        "→ parada preventiva hasta recuperar video..."
                    )
                    robot_client.enviar_comando("parar")
                    depth_bridge.reset()
                    en_pausa_camara = True
                    en_pausa_yield = False
                time.sleep(0.08)
                continue
            if en_pausa_camara:
                print("✅ [EXPLORA RL] Video recuperado; reanudando exploración.")
                en_pausa_camara = False

            need_depth_map = bool(hud is not None and hud.is_running and hud.show_heatmap)
            depth_res = depth_bridge.process_frame(rgb, return_depth_map=need_depth_map)
            ecmd = explore_ctrl.compute_command(depth_res.sectors, deterministic=True)

            if hud is not None and hud.is_running:
                hud.update_telemetry(
                    HudTelemetry(
                        sectors=depth_res.sectors,
                        state=ecmd.state,
                        cmd_vx=float(ecmd.cmd[0]),
                        cmd_w=float(ecmd.cmd[2]),
                        min_dist_m=ecmd.min_distance_m,
                        latency_ms=depth_res.latency_ms,
                        floor_scale=depth_bridge._last_floor_scale,
                        provider=depth_bridge.active_provider,
                        backend=depth_bridge.backend,
                        depth_map=depth_res.depth_map,
                        mode_label="EXPLORA",
                        max_range_m=depth_bridge.max_range_m,
                        updated_ts=time.perf_counter(),
                    )
                )

            if ecmd.needs_head_scan:
                en_pausa_yield = False
                if not _ejecutar_escaneo_cabeza(reader, depth_bridge, explore_ctrl):
                    break
                continue

            if ecmd.should_pause:
                if not en_pausa_yield:
                    print(
                        f"🧍 [EXPLORA RL | YIELD] Persona/obstáculo cercano ({ecmd.min_distance_m:.2f}m), "
                        "cediendo el paso..."
                    )
                    robot_client.enviar_comando("parar")
                    en_pausa_yield = True
            else:
                en_pausa_yield = False
                robot_client.enviar_comando(ecmd.to_tcp_line())

            step_log_counter += 1
            if step_log_counter % 10 == 0:
                print(
                    f"🧭 [EXPLORA RL | {ecmd.state}] MinDist={ecmd.min_distance_m:.2f}m | "
                    f"Depth={depth_res.latency_ms:.0f}ms[{depth_bridge.active_provider}] | "
                    f"Cmd=({ecmd.cmd[0]:+.2f}, {ecmd.cmd[2]:+.2f})"
                )

            elapsed = time.perf_counter() - t0
            if elapsed < control_period:
                time.sleep(control_period - elapsed)
    finally:
        if hud is not None:
            hud.stop()
        reader.stop()
        depth_bridge.close()
        robot_client.enviar_comando("parar")
        print("🛑 [EXPLORACIÓN RL] Hilo de exploración finalizado (VRAM liberada).")

def main():
    global app_activa, ultimo_tiempo_comando
    
    print("\n=======================================================")
    print(f"🤖 SISTEMA DE CONTROL POR VOZ E IA LOCAL ({NOMBRE_ROBOT}) - v2.1 Clean Architecture")
    print("=======================================================")
    print(f"Palabra clave requerida: '{NOMBRE_ROBOT}' (ejemplo: '{NOMBRE_ROBOT} saluda')")
    print(f"Ollama VLM bajo demanda (solo en 'describe') | Depth='{DEPTH_BACKEND}' ({DEPTH_DEVICE}) | HUD={'ON' if EXPLORE_SHOW_HUD else 'OFF'}")
    print("=======================================================\n")

    hilo_audio = threading.Thread(target=audio_capture.iniciar_captura, daemon=True)
    hilo_proc = threading.Thread(target=hilo_procesamiento_voz, daemon=True)
    hilo_audio.start()
    hilo_proc.start()

    tts.speak(f"Hola, soy {NOMBRE_ROBOT}. Estoy listo para tus comandos.")
    ultimo_tiempo_comando = time.time()

    try:
        thread_exploracion = None
        thread_vigilancia = None

        while True:
            # Mantener activo el contador de actividad mientras dura la exploración autónoma
            # para evitar que la vigilancia facial YuNet se dispare justo al decir "Nelson, para".
            if modo_exploracion_evento.is_set():
                ultimo_tiempo_comando = time.time()

            # Disparar vigilancia facial en segundo plano de manera no bloqueante
            if not modo_exploracion_evento.is_set() and not vigilancia_en_curso.is_set():
                if (time.time() - ultimo_tiempo_comando) > TIEMPO_INACTIVIDAD_MAX:
                    cancelar_vigilancia_evento.clear()
                    vigilancia_en_curso.set()

                    def worker_vigilancia():
                        try:
                            def rutina_de_saludo():
                                tts.speak("¡Hola! ¡Qué gusto verte!")
                                robot_client.enviar_comando("saluda")

                            ejecutar_ronda_vigilancia_yunet(
                                robot_client,
                                vision_client.tomar_foto,
                                rutina_de_saludo,
                                cancelar_evento=cancelar_vigilancia_evento
                            )
                        finally:
                            vigilancia_en_curso.clear()

                    thread_vigilancia = threading.Thread(target=worker_vigilancia, daemon=True)
                    thread_vigilancia.start()
                    ultimo_tiempo_comando = time.time()

            try:
                intent_id = comando_cola.get(timeout=0.2)
                ultimo_tiempo_comando = time.time()
                # Prioridad total a la voz: cancelar cualquier ronda de vigilancia activa
                if vigilancia_en_curso.is_set():
                    cancelar_vigilancia_evento.set()
            except queue.Empty:
                if thread_exploracion is not None and not thread_exploracion.is_alive():
                    modo_exploracion_evento.clear()
                    thread_exploracion = None
                continue

            if intent_id == "parar":
                print(f"🛑 [{NOMBRE_ROBOT}]: Deteniendo robot...")
                cancelar_vigilancia_evento.set()
                modo_exploracion_evento.clear()
                detener_evento.set()
                robot_client.enviar_comando("parar")
                robot_client.centrar_cabeza(forzar=True)
                if thread_exploracion is not None and thread_exploracion.is_alive():
                    thread_exploracion.join(timeout=5)
                thread_exploracion = None
                continue

            if modo_exploracion_evento.is_set():
                print(f"⚠️ [{NOMBRE_ROBOT}]: En modo exploración. Di '{NOMBRE_ROBOT}, para' para detener primero.")
                continue

            detener_evento.clear()

            if intent_id == "explora":
                print(f"\n🚀 [{NOMBRE_ROBOT} - MODO EXPLORACIÓN RL ACTIVADO] Visión Monocular + PPO (10 Hz)...")
                tts.speak("Modo exploración autónoma activado.")
                detener_evento.clear()
                modo_exploracion_evento.set()
                thread_exploracion = threading.Thread(target=hilo_exploracion, daemon=True)
                thread_exploracion.start()

            elif intent_id == "describe":
                # Precargar Ollama en paralelo mientras Nelson toma las 3 fotos panorámicas (~5 s)
                # para ocultar la latencia de carga en VRAM y liberar automáticamente con keep_alive="0"
                threading.Thread(
                    target=llm.precalentar_modelo,
                    kwargs={"keep_alive": "2m"},
                    daemon=True,
                ).start()
                panorama_ruta = vision_client.capturar_tres_fotos(detener_evento, en_blanco_y_negro=False)
                if panorama_ruta and os.path.exists(panorama_ruta):
                    imagen_b64 = vision_client.convertir_imagen_a_base64(panorama_ruta)
                    desc = llm.identificar_persona(imagen_b64)
                    print(f"\n👁️ [DESCRIPCIÓN IA]: {desc}\n")
                    tts.speak(desc)
                    if os.path.exists(panorama_ruta):
                        os.remove(panorama_ruta)
                else:
                    llm.descargar_modelo(timeout=1.0)

            elif intent_id in COMANDO_SOCKET:
                robot_client.enviar_comando(COMANDO_SOCKET[intent_id])

            else:
                print(f"❓ [{NOMBRE_ROBOT}]: Intención desconocida: '{intent_id}'")

    except KeyboardInterrupt:
        print("\n⏹️ Interrupción por teclado")
    finally:
        app_activa = False
        cancelar_vigilancia_evento.set()
        audio_capture.detener()
        try:
            robot_client.centrar_cabeza(forzar=True)
        except Exception:
            pass
        robot_client.cerrar()
        llm.descargar_modelo()

if __name__ == "__main__":
    main()