import socket
import threading
import time

try:
    from config import settings
    from config.settings import DIR_IP, ROBOT_PORT, ROBOT_BACKEND
except ImportError:
    from pc_client.config import settings
    from pc_client.config.settings import DIR_IP, ROBOT_PORT, ROBOT_BACKEND

class RobotClient:
    def __init__(self, ip=None, port=None):
        effective_backend = getattr(settings, "ROBOT_BACKEND", ROBOT_BACKEND)
        if globals().get("ROBOT_BACKEND") == "simulation":
            effective_backend = "simulation"

        self.backend = effective_backend
        effective_ip = ip if ip is not None else globals().get("DIR_IP", getattr(settings, "DIR_IP", DIR_IP))
        self.ip = effective_ip
        self.port = port if port is not None else globals().get("ROBOT_PORT", getattr(settings, "ROBOT_PORT", ROBOT_PORT))

        if effective_backend == "simulation":
            if self.ip not in ("127.0.0.1", "localhost") or globals().get("DIR_IP") not in ("127.0.0.1", "localhost"):
                raise RuntimeError("SAFETY ERROR: In simulation mode, DIR_IP must be 127.0.0.1")

        print('[INFO] Iniciando controlador de dirección con autoreconexión...')
        self.lock = threading.Lock()
        self.sock = None
        self.cabeza_pan = "centro"
        self.cabeza_tilt = "frente"
        self._conectar_socket()

    def _conectar_socket(self):
        """Cierra el socket anterior si existía y abre una nueva conexión con Keep-Alive."""
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

        try:
            nuevo_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            nuevo_sock.settimeout(4.0)
            
            # Habilitar TCP Keep-Alive
            nuevo_sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            # En Windows: sondeo cada 5s de inactividad, intervalo 2s
            if hasattr(socket, 'SIO_KEEPALIVE_VALS'):
                nuevo_sock.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 5000, 2000))

            nuevo_sock.connect((self.ip, self.port))
            # Timeout prudente de 4.0s para evitar bloqueos indefinidos en envío/recepción
            nuevo_sock.settimeout(4.0)
            self.sock = nuevo_sock
            print('[INFO] 🔗 Conexión por socket establecida correctamente con el robot.')
            return True
        except Exception as e:
            print(f'[ERROR] No se pudo conectar al robot en {self.ip}:{self.port}: {e}')
            self.sock = None
            return False

    def _enviar_con_reintento(self, payload, reintentos=3):
        """Envía datos por el socket con reconexión automática si se interrumpió el enlace."""
        with self.lock:
            for intento in range(reintentos):
                if self.sock is None:
                    print('[INFO] 🔄 Reabriendo conexión con el robot...')
                    if not self._conectar_socket():
                        time.sleep(0.3)
                        continue

                try:
                    self.sock.sendall(payload.encode('utf-8'))
                    return True
                except (socket.error, BrokenPipeError, ConnectionResetError, OSError) as e:
                    print(f'[ADVERTENCIA] ⚠️ Enlace TCP interrumpido ({e}). Reconectando (intento {intento + 1}/{reintentos})...')
                    self._conectar_socket()
                    time.sleep(0.2)

            print(f'[ERROR] ❌ No se pudo enviar el comando tras {reintentos} intentos.')
            return False

    def centrar_cabeza(self, forzar=False):
        """Centra la cabeza a posición frontal y horizontal de forma segura e independiente."""
        # 1. Recentrar paneo horizontal (servo 23)
        try:
            if forzar or self.cabeza_pan != 'centro':
                self.mover_camara('centro')
        except Exception as e_pan:
            print(f"[ADVERTENCIA] Error recentrando paneo horizontal: {e_pan}")

        # 2. Recentrar inclinación vertical (servo 24)
        try:
            if forzar or self.cabeza_tilt != 'frente':
                self.inclinar_camara('frente')
        except Exception as e_tilt:
            print(f"[ADVERTENCIA] Error recentrando inclinación vertical: {e_tilt}")

    def enviar_comando(self, direccion):
        # Si se envía una acción motriz y la cabeza está volteada, recentrarla primero (salvo saludos, parada o control continuo vel)
        if not direccion.startswith(("servo_", "vel ")) and direccion not in ("parar", "saluda", "ola"):
            if self.cabeza_pan != "centro" or self.cabeza_tilt != "frente":
                self.centrar_cabeza()

        comando = f"{direccion}\n"
        if self._enviar_con_reintento(comando):
            if not direccion.startswith("vel "):
                print(f'[INFO] ➡️ Comando enviado al robot: {direccion}')

    def mover_camara(self, posicion):
        comando = f"servo_{posicion}\n"
        if self._enviar_con_reintento(comando):
            self.cabeza_pan = posicion.lower()
            # Pausa natural para completar el giro suave de paneo y estabilizar la visión (0.70s)
            time.sleep(0.70)

    def inclinar_camara(self, inclinacion):
        """Envía servo_arriba o servo_frente al robot."""
        comando = f"servo_{inclinacion}\n"
        if self._enviar_con_reintento(comando):
            self.cabeza_tilt = inclinacion.lower()
            # Pausa natural para inclinación vertical suave (0.45s)
            time.sleep(0.45)

    def cerrar(self):
        with self.lock:
            if self.sock:
                try:
                    self.sock.close()
                    print('[INFO] Socket cerrado.')
                except Exception:
                    pass
                self.sock = None
