#!/usr/bin/env python3
# encoding: utf-8
"""
Control de Marcha T800 para Robot HIWONDER - NELSON
Servidor TCP Modular con Despachador en Cascada de 4 Niveles:
1. Hardware base y marcha en tiempo real (GaitManager / Servos cuello / vel continuo + Watchdog)
2. Acciones personalizadas dinámicas (custom_actions/: .py / .d6a)
3. Cinemáticas oficiales de fábrica (ActionGroups/: .d6a)
4. Fail-Safe sin desconexión de socket
"""

import os
import signal
import sys
import time
import socket
import importlib.util
from time import sleep

# =====================================================================
# PARÁMETROS FÍSICOS SEGUROS PARA EXPLORACIÓN CONTINUA (TAREA 3 - `vel`)
# Caminata recta normal (gear=3) + giro suave estabilizado (gear=2, sin strafe y, con rampa).
# Todos ajustables vía variables de entorno sin modificar código.
# =====================================================================
VEL_STEP_GEAR = int(os.environ.get("VEL_STEP_GEAR", "3"))              # Engranaje recto Hiwonder (1..4)
VEL_TURN_GEAR = int(os.environ.get("VEL_TURN_GEAR", "2"))              # Engranaje más pausado al girar
VEL_TURN_ENTER_DEG = float(os.environ.get("VEL_TURN_ENTER_DEG", "3.0"))# Umbral para bajar a gear de giro
VEL_TURN_EXIT_DEG = float(os.environ.get("VEL_TURN_EXIT_DEG", "1.5"))  # Histéresis para volver a gear recto
VEL_MAX_X_AMP = float(os.environ.get("VEL_MAX_X_AMP", "0.020"))        # Amplitud máxima frontal (m/paso)
VEL_MAX_Y_AMP = float(os.environ.get("VEL_MAX_Y_AMP", "0.0"))          # 0.0 en físico evita balanceo lateral al girar
VEL_MAX_ROT_DEG = float(os.environ.get("VEL_MAX_ROT_DEG", "6.5"))      # Giro suave (+izq / -der, deg/paso)
VEL_X_DEADZONE = float(os.environ.get("VEL_X_DEADZONE", "0.002"))      # Zona muerta para pivot limpio en sitio
VEL_SLEW_X_PER_S = float(os.environ.get("VEL_SLEW_X_PER_S", "0.018"))  # Rampa máxima de avance (m/s)
VEL_SLEW_ROT_PER_S = float(os.environ.get("VEL_SLEW_ROT_PER_S", "7.0"))# Rampa máxima de giro (deg/s)
VEL_WATCHDOG_TIMEOUT_S = float(os.environ.get("VEL_WATCHDOG_TIMEOUT_S", "1.8"))
SERVO_EXPLORA_PULSE = int(os.environ.get("SERVO_EXPLORA_PULSE", "480"))  # Inclinación ligera física (~-5° bajo frente)

# Referencias globales inicializadas en tiempo de ejecución (ROS en Raspberry Pi)
rospy = None
gait_manager = None
official_motion_manager = None
custom_motion_manager = None
setServoPulse = None
setBusServoPulse = None

ACTION_GROUPS_DIR = '/home/ubuntu/software/ainex_controller/ActionGroups'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CUSTOM_ACTIONS_DIR = os.path.join(BASE_DIR, 'custom_actions')


def _clip(value, lo, hi):
    return max(lo, min(hi, float(value)))


def parse_vel_command(comando):
    """
    Parsea una línea TCP `vel <a_vx> <a_vy> <a_w>` con valores normalizados en [-1, 1].
    Retorna `(a_vx, a_vy, a_w)` o `None` si el formato es inválido.
    """
    parts = comando.strip().split()
    if len(parts) < 4 or parts[0].lower() != "vel":
        return None
    try:
        a_vx = _clip(float(parts[1]), -1.0, 1.0)
        a_vy = _clip(float(parts[2]), -1.0, 1.0)
        a_w = _clip(float(parts[3]), -1.0, 1.0)
    except (ValueError, TypeError):
        return None
    return (a_vx, a_vy, a_w)


def map_vel_to_physical_gait(
    a_vx,
    a_vy,
    a_w,
    step_gear=None,
    max_x_amp=None,
    max_y_amp=None,
    max_rot_deg=None,
    x_deadzone=None,
):
    """
    Mapea comandos normalizados `[-1, 1]^3` al espacio seguro de Hiwonder `GaitManager.move`:
    - `step_velocity`: SIEMPRE entero (`1..4`) para compatibilidad estricta con ROS walking_module.
    - `x_amplitude`: `[0.0 .. max_x_amp]` m/paso (zona muerta < x_deadzone -> 0.0 para pivotar limpio).
    - `y_amplitude`: `[-max_y_amp .. +max_y_amp]` m/paso.
    - `rotation_angle`: `[-max_rot_deg .. +max_rot_deg]` deg/paso (`+` izquierda, `-` derecha).
    """
    gear = VEL_STEP_GEAR if step_gear is None else int(step_gear)
    gear = max(1, min(4, int(gear)))
    mx = VEL_MAX_X_AMP if max_x_amp is None else float(max_x_amp)
    my = VEL_MAX_Y_AMP if max_y_amp is None else float(max_y_amp)
    mr = VEL_MAX_ROT_DEG if max_rot_deg is None else float(max_rot_deg)
    dz = VEL_X_DEADZONE if x_deadzone is None else float(x_deadzone)

    v_x_norm = (_clip(a_vx, -1.0, 1.0) + 1.0) * 0.5
    x_amp = mx * v_x_norm
    if x_amp < dz:
        x_amp = 0.0
    y_amp = _clip(a_vy, -1.0, 1.0) * my
    rot_deg = _clip(a_w, -1.0, 1.0) * mr
    return (gear, round(x_amp, 5), round(y_amp, 5), round(rot_deg, 2))


class VelWatchdog:
    """Watchdog de seguridad local para marcha continua `vel` ante pérdida de Wi-Fi o bloqueo del PC."""

    def __init__(self, timeout_s=VEL_WATCHDOG_TIMEOUT_S):
        self.timeout_s = max(0.3, float(timeout_s))
        self.active = False
        self.last_vel_ts = 0.0

    def mark_vel(self, now=None):
        ts = time.monotonic() if now is None else float(now)
        was_active = self.active
        self.active = True
        self.last_vel_ts = ts
        return not was_active  # True solo en la transición reposo -> vel activo

    def clear(self):
        was_active = self.active
        self.active = False
        self.last_vel_ts = 0.0
        return was_active

    def is_expired(self, now=None):
        if not self.active:
            return False
        ts = time.monotonic() if now is None else float(now)
        return (ts - self.last_vel_ts) > self.timeout_s


class VelSmoother:
    """
    Suavizador biomecánico de transiciones para el robot físico Nelson:
    - Aplica rampa (slew-rate) sobre `x_amp` y `rot_deg` para evitar tirones al iniciar/frenar un giro.
    - Conmuta con histéresis entre `VEL_STEP_GEAR` (3, caminata recta) y `VEL_TURN_GEAR` (2, giro estable).
    - Evita re-publicar micro-fluctuaciones innecesarias a `GaitManager.move()`.
    """

    def __init__(
        self,
        straight_gear=VEL_STEP_GEAR,
        turn_gear=VEL_TURN_GEAR,
        turn_enter_deg=VEL_TURN_ENTER_DEG,
        turn_exit_deg=VEL_TURN_EXIT_DEG,
        slew_x_per_s=VEL_SLEW_X_PER_S,
        slew_rot_per_s=VEL_SLEW_ROT_PER_S,
    ):
        self.straight_gear = max(1, min(4, int(straight_gear)))
        self.turn_gear = max(1, min(4, int(turn_gear)))
        self.turn_enter_deg = float(turn_enter_deg)
        self.turn_exit_deg = float(turn_exit_deg)
        self.slew_x_per_s = max(0.002, float(slew_x_per_s))
        self.slew_rot_per_s = max(1.0, float(slew_rot_per_s))
        self.reset()

    def reset(self):
        self.cur_x = 0.0
        self.cur_y = 0.0
        self.cur_rot = 0.0
        self.cur_gear = self.straight_gear
        self._last_ts = None
        self._last_sent = None

    @staticmethod
    def _slew(cur, target, max_delta):
        diff = target - cur
        if abs(diff) <= max_delta:
            return target
        return cur + (max_delta if diff > 0.0 else -max_delta)

    def update(self, target_x, target_y, target_rot, now=None):
        ts = time.monotonic() if now is None else float(now)
        if self._last_ts is None:
            dt = 0.25
        else:
            dt = max(0.05, min(0.50, ts - self._last_ts))
        self._last_ts = ts

        self.cur_x = self._slew(self.cur_x, float(target_x), self.slew_x_per_s * dt)
        self.cur_y = self._slew(self.cur_y, float(target_y), 0.008 * dt)
        self.cur_rot = self._slew(self.cur_rot, float(target_rot), self.slew_rot_per_s * dt)

        # Histéresis de cadencia: paso normal (3) recto, paso más estable (2) durante giros
        abs_rot = abs(self.cur_rot)
        if self.cur_gear != self.turn_gear and abs_rot >= self.turn_enter_deg:
            self.cur_gear = self.turn_gear
        elif self.cur_gear != self.straight_gear and abs_rot <= self.turn_exit_deg:
            self.cur_gear = self.straight_gear

        # Al girar fuerte (> 3.5°), limitar suavemente el avance frontal para mantener ZMP centrado
        eff_x = self.cur_x
        if abs_rot >= 3.5:
            eff_x = min(eff_x, 0.008)
        if eff_x < VEL_X_DEADZONE:
            eff_x = 0.0

        cmd = (int(self.cur_gear), round(eff_x, 4), round(self.cur_y, 4), round(self.cur_rot, 1))
        if self._last_sent is None:
            should_send = True
        else:
            lg, lx, ly, lr = self._last_sent
            should_send = (
                cmd[0] != lg
                or abs(cmd[1] - lx) >= 0.002
                or abs(cmd[2] - ly) >= 0.001
                or abs(cmd[3] - lr) >= 0.8
            )
        if should_send:
            self._last_sent = cmd
        return cmd, should_send


vel_watchdog = VelWatchdog()
vel_smoother = VelSmoother()
_current_pan_pulse = 500


def _log_info(msg, *args):
    if rospy is not None:
        rospy.loginfo(msg, *args)


def _log_warn(msg, *args):
    if rospy is not None:
        rospy.logwarn(msg, *args)


def _log_err(msg, *args):
    if rospy is not None:
        rospy.logerr(msg, *args)


def detener_marcha_segura(motivo=""):
    """Detiene inmediatamente GaitManager y limpia el estado del watchdog y suavizador."""
    vel_watchdog.clear()
    vel_smoother.reset()
    if gait_manager is not None:
        try:
            gait_manager.stop()
        except Exception as e:
            _log_warn(f"⚠️ Error al detener gait_manager: {e}")
    if motivo:
        _log_warn(motivo)


def mover_camara(direccion_camara):
    """Mueve suavemente el servo horizontal 23 (duración proporcional al recorrido para cuidar el cable USB)."""
    global _current_pan_pulse
    posicion = {
        "servo_derecha": 250,
        "servo_centro": 500,
        "servo_izquierda": 750,
    }.get(direccion_camara.lower())

    if posicion is not None:
        delta = abs(posicion - _current_pan_pulse)
        duracion_ms = 1800 if delta >= 400 else 1100
        setServoPulse(23, posicion, duracion_ms)
        _current_pan_pulse = posicion
        sleep(duracion_ms / 1000.0)
        _log_info(f"📸 Cámara movida suavemente a {direccion_camara.upper()} ({posicion}, {duracion_ms}ms)")
    else:
        _log_warn(f"⚠️ Comando de cámara no reconocido: {direccion_camara}")


def inclinar_cabeza(inclinacion):
    """Controla suavemente el servo vertical 24 de la cabeza (incluye `servo_explora` calibrado al físico, pulso 480)."""
    pulso = {
        "servo_arriba": 630,
        "servo_frente": 500,
        "servo_explora": SERVO_EXPLORA_PULSE,
        "servo_abajo": 350,
    }.get(inclinacion.lower())

    if pulso is not None:
        setServoPulse(24, pulso, 1000)
        sleep(1.0)
        _log_info(f"↕️ Cuello vertical suave a {inclinacion.upper()} ({pulso}, 1000ms)")
    else:
        _log_warn(f"⚠️ Comando de inclinación no reconocido: {inclinacion}")


def ejecutar_accion_python(ruta_script):
    """Carga y ejecuta dinámicamente un script Python personalizado."""
    vel_watchdog.clear()
    try:
        nombre = os.path.basename(ruta_script)
        _log_info(f"🐍 [Nivel 2] Ejecutando acción Python: {nombre}...")
        spec = importlib.util.spec_from_file_location("custom_action_module", ruta_script)
        modulo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(modulo)

        if hasattr(modulo, "run"):
            import inspect
            sig = inspect.signature(modulo.run)
            if len(sig.parameters) >= 3:
                modulo.run(gait_manager, setBusServoPulse, setServoPulse)
            else:
                modulo.run(gait_manager, setBusServoPulse)
            _log_info(f"✅ Acción Python completada con éxito: {nombre}")
        else:
            _log_warn(f"⚠️ El script {nombre} no tiene función 'run(gait_manager, setBusServoPulse)'")
    except Exception as e:
        _log_err(f"❌ Error ejecutando acción Python {ruta_script}: {e}")
        try:
            gait_manager.enable()
        except Exception:
            pass


def ejecutar_accion_motion(manager, nombre_accion):
    """Ejecuta un grupo de acción .d6a desactivando temporalmente la marcha."""
    vel_watchdog.clear()
    gait_manager.stop()
    gait_manager.disable()
    if manager:
        try:
            _log_info(f"🎬 Ejecutando cinemática .d6a: '{nombre_accion}'...")
            manager.run_action(nombre_accion)
            _log_info(f"✅ Cinemática completada: '{nombre_accion}'")
        except Exception as e:
            _log_warn(f"❌ Error al ejecutar cinemática {nombre_accion}: {e}")
    else:
        _log_warn("MotionManager no está disponible.")
    gait_manager.enable()


def ejecutar_comando(comando, now=None):
    """Despachador en cascada de 4 niveles."""
    comando = comando.lower().strip()
    if not comando:
        return

    # Evitar inundar journalctl en comandos continuos vel a ~5-7 Hz
    if not comando.startswith("vel "):
        _log_info("Comando recibido por socket: %s", comando)

    # -------------------------------------------------------------
    # NIVEL 1: Hardware base y marcha (Crítico / Tiempo Real)
    # -------------------------------------------------------------
    if comando in ["servo_derecha", "servo_centro", "servo_izquierda"]:
        mover_camara(comando)
        return
    elif comando in ["servo_arriba", "servo_frente", "servo_explora", "servo_abajo"]:
        inclinar_cabeza(comando)
        return
    elif comando in ["parar", "stop", "detener"]:
        detener_marcha_segura()
        _log_info("🛑 Movimiento detenido")
        return
    elif comando.startswith("vel "):
        parsed = parse_vel_command(comando)
        if parsed is None:
            _log_warn(f"⚠️ Comando vel malformado: '{comando}'")
            return
        _, target_x, target_y, target_rot = map_vel_to_physical_gait(*parsed)
        entered_vel = vel_watchdog.mark_vel(now=now)
        if entered_vel:
            vel_smoother.reset()
            # Habilitar GaitManager solo en la transición de entrada para evitar micro-pausas en marcha
            try:
                gait_manager.enable()
            except Exception:
                pass
            _log_info(
                "🚀 [EXPLORA] Modo vel suave activo (gear recto=%d/giro=%d, max_x=%.3fm, max_y=%.3fm, max_rot=%.1f°)",
                VEL_STEP_GEAR,
                VEL_TURN_GEAR,
                VEL_MAX_X_AMP,
                VEL_MAX_Y_AMP,
                VEL_MAX_ROT_DEG,
            )
        (step_vel, x_amp, y_amp, rot_deg), should_send = vel_smoother.update(
            target_x, target_y, target_rot, now=now
        )
        if entered_vel or should_send:
            gait_manager.move(step_vel, x_amp, y_amp, rot_deg)
        return
    elif comando == "adelante":
        vel_watchdog.clear()
        gait_manager.move(3, 0.02, 0, 0)
        rospy.sleep(3)
        gait_manager.stop()
        return
    elif comando == "atras":
        vel_watchdog.clear()
        gait_manager.move(3, -0.02, 0, 0)
        rospy.sleep(3)
        gait_manager.stop()
        return
    elif comando == "izquierda":
        vel_watchdog.clear()
        gait_manager.move(3, 0.02, 0, 8)
        rospy.sleep(3)
        gait_manager.stop()
        return
    elif comando == "derecha":
        vel_watchdog.clear()
        gait_manager.move(3, 0.02, 0, -8)
        rospy.sleep(3)
        gait_manager.stop()
        return

    # Normalizar identificador para búsqueda en carpetas
    nombre_limpio = comando.replace(".py", "").replace(".d6a", "").replace(" ", "_")

    # -------------------------------------------------------------
    # NIVEL 2: Acciones personalizadas (custom_actions/ - Máxima prioridad)
    # -------------------------------------------------------------
    # 2A. Script Python (.py)
    ruta_custom_py = os.path.join(CUSTOM_ACTIONS_DIR, f"{nombre_limpio}.py")
    if os.path.exists(ruta_custom_py):
        ejecutar_accion_python(ruta_custom_py)
        return

    # 2B. Cinemática .d6a en custom_actions/
    ruta_custom_d6a = os.path.join(CUSTOM_ACTIONS_DIR, f"{nombre_limpio}.d6a")
    if os.path.exists(ruta_custom_d6a):
        _log_info(f"📁 [Nivel 2] Cinemática propia detectada: {nombre_limpio}.d6a")
        ejecutar_accion_motion(custom_motion_manager, nombre_limpio)
        return

    # -------------------------------------------------------------
    # NIVEL 3: Cinemáticas oficiales de Hiwonder (/ActionGroups/)
    # -------------------------------------------------------------
    alias_oficiales = {
        "saluda": "greet",
        "saludar": "greet",
        "greet": "greet",
        "baila": "twist",
        "bailar": "twist",
        "baile": "twist",
        "twist": "twist",
        "pase_robot": "wave",
        "pase": "wave",
        "pase_del_robot": "wave",
        "wave": "wave",
        "ola": "wave",
        "stand": "stand",
        "firmes": "stand",
        "parate": "stand",
        "walk_ready": "walk_ready",
        "listo": "walk_ready",
        "posicion_caminar": "walk_ready",
        "patea": "right_shot",
        "patea_der": "right_shot",
        "right_shot": "right_shot",
        "patada_derecha": "right_shot",
        "patea_izq": "left_shot",
        "left_shot": "left_shot",
        "patada_izquierda": "left_shot",
        "levantate": "lie_to_stand",
        "recuperate": "lie_to_stand",
        "lie_to_stand": "lie_to_stand",
        "recline_to_stand": "recline_to_stand",
        "brazos_atras": "hand_back",
        "hand_back": "hand_back",
        "abre_brazos": "hand_open",
        "hand_open": "hand_open",
    }

    accion_target = alias_oficiales.get(nombre_limpio, nombre_limpio)
    ruta_oficial_d6a = os.path.join(ACTION_GROUPS_DIR, f"{accion_target}.d6a")
    if os.path.exists(ruta_oficial_d6a):
        _log_info(f"📚 [Nivel 3] Cinemática oficial Hiwonder: {accion_target}.d6a")
        ejecutar_accion_motion(official_motion_manager, accion_target)
        return

    # -------------------------------------------------------------
    # NIVEL 4: Fail-Safe (Comando no reconocido)
    # -------------------------------------------------------------
    _log_warn(f"⚠️ Comando no reconocido en ningún nivel: '{comando}'")


def verificar_watchdog(now=None):
    """Comprueba si el watchdog de marcha continua expiró y detiene al robot de forma segura."""
    if vel_watchdog.is_expired(now=now):
        detener_marcha_segura(
            f"⏱️ Watchdog vel expirado (>{vel_watchdog.timeout_s:.1f}s sin comandos): parada de seguridad"
        )
        return True
    return False


def _init_ros_hardware():
    """Inicializa nodo ROS, GaitManager, MotionManagers y controladores de servo en la Raspberry Pi."""
    global rospy, gait_manager, official_motion_manager, custom_motion_manager
    global setServoPulse, setBusServoPulse

    import rospy as _rospy
    from ainex_kinematics.gait_manager import GaitManager
    from ainex_kinematics.motion_manager import MotionManager
    import servo_controller as _sc

    rospy = _rospy
    setServoPulse = _sc.setServoPulse
    setBusServoPulse = _sc.setBusServoPulse

    rospy.init_node('tcp_gait_server')
    gait_manager = GaitManager()
    rospy.sleep(0.2)

    try:
        official_motion_manager = MotionManager(ACTION_GROUPS_DIR)
    except Exception as e:
        rospy.logwarn(f"No se pudo cargar MotionManager oficial ({ACTION_GROUPS_DIR}): {e}")
        official_motion_manager = None

    try:
        if not os.path.exists(CUSTOM_ACTIONS_DIR):
            os.makedirs(CUSTOM_ACTIONS_DIR)
        custom_motion_manager = MotionManager(CUSTOM_ACTIONS_DIR)
    except Exception as e:
        rospy.logwarn(f"No se pudo cargar MotionManager para custom_actions: {e}")
        custom_motion_manager = None


def main():
    _init_ros_hardware()

    def _on_sigterm(_signum, _frame):
        detener_marcha_segura("🛑 Señal SIGTERM recibida: deteniendo marcha antes de salir")
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _on_sigterm)

    HOST = '0.0.0.0'
    PORT = 9000
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((HOST, PORT))
    sock.listen(5)
    sock.settimeout(1.0)

    rospy.loginfo(
        "Servidor TCP escuchando en puerto %d (vel gear=%d, max_x=%.3fm, max_rot=%.1f°, watchdog=%.1fs)...",
        PORT,
        VEL_STEP_GEAR,
        VEL_MAX_X_AMP,
        VEL_MAX_ROT_DEG,
        VEL_WATCHDOG_TIMEOUT_S,
    )

    try:
        while not rospy.is_shutdown():
            try:
                rospy.loginfo("Esperando conexión de cliente...")
                conn, addr = sock.accept()
                conn.settimeout(0.25)  # Timeout corto para supervisar watchdog continuamente
                rospy.loginfo("Conexión aceptada desde %s", addr)

                try:
                    with conn:
                        buffer = ""
                        while not rospy.is_shutdown():
                            try:
                                data = conn.recv(1024)
                                if not data:
                                    rospy.logwarn("Cliente desconectado.")
                                    break
                                buffer += data.decode('utf-8', errors='ignore')
                                while '\n' in buffer:
                                    linea_comando, buffer = buffer.split('\n', 1)
                                    comando_limpio = linea_comando.strip()
                                    if comando_limpio:
                                        ejecutar_comando(comando_limpio)
                            except socket.timeout:
                                verificar_watchdog()
                                continue
                            except (ConnectionResetError, BrokenPipeError):
                                rospy.logwarn("Conexión reiniciada por el cliente.")
                                break
                            verificar_watchdog()
                finally:
                    # Fail-Safe crítico: si el cliente se desconecta en modo vel, detener al robot de inmediato
                    if vel_watchdog.active:
                        detener_marcha_segura("🔌 Cliente desconectado en modo vel: parada de seguridad")
            except socket.timeout:
                verificar_watchdog()
                continue
            except Exception as e:
                if not rospy.is_shutdown():
                    rospy.logwarn(f"Aviso de conexión: {e}")
                time.sleep(1)

    except KeyboardInterrupt:
        rospy.loginfo("Interrupción recibida. Cerrando servidor...")
    finally:
        detener_marcha_segura()
        try:
            sock.close()
        except Exception:
            pass
        rospy.loginfo("Socket cerrado.")


if __name__ == "__main__":
    main()
