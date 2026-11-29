import cv2
import os
import time
import base64
import urllib.request
import numpy as np
from config.settings import DIR_IP
try:
    from config.settings import CAMERA_PORT, ROBOT_BACKEND
except ImportError:
    CAMERA_PORT = 8080
    ROBOT_BACKEND = "physical"

class RobotVision:
    def __init__(self, controlador):
        self.controlador = controlador

    def tomar_foto(self, nombre_archivo, timeout_s=1.2):
        """
        Captura un fotograma rápido y seguro de la cámara del robot sin bloqueos de FFmpeg.
        Intenta endpoints directos de snapshot y si no, extrae un frame JPEG del stream MJPEG.
        """
        # 1. Endpoints directos de snapshot (ultrarrápidos, 10-30 ms, compatibles con simulación y ROS)
        candidate_urls = [
            f"http://{DIR_IP}:{CAMERA_PORT}/snapshot?topic=/camera/image_raw",
            f"http://{DIR_IP}:{CAMERA_PORT}/snapshot",
            f"http://{DIR_IP}:{CAMERA_PORT}/snapshot.jpg",
        ]
        for url in candidate_urls:
            try:
                req = urllib.request.Request(url, headers={'User-Agent': 'AiNexVision/2.0'})
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    if resp.status == 200:
                        jpeg_bytes = resp.read()
                        if jpeg_bytes and len(jpeg_bytes) > 200:
                            nparr = np.frombuffer(jpeg_bytes, np.uint8)
                            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                            if img is not None and img.size > 0:
                                cv2.imwrite(nombre_archivo, img)
                                return nombre_archivo
            except Exception:
                continue

        # 2. Extracción directa del primer frame de un stream MJPEG por delimitadores JPEG
        stream_url = f"http://{DIR_IP}:{CAMERA_PORT}/stream?topic=/camera/image_raw"
        try:
            req = urllib.request.Request(stream_url, headers={'User-Agent': 'AiNexVision/2.0', 'Accept': 'image/jpeg'})
            with urllib.request.urlopen(req, timeout=timeout_s) as stream:
                buffer = b""
                t_inicio = time.time()
                while time.time() - t_inicio < timeout_s:
                    chunk = stream.read(4096)
                    if not chunk:
                        break
                    buffer += chunk
                    a = buffer.find(b'\xff\xd8')
                    b = buffer.find(b'\xff\xd9')
                    if a != -1 and b != -1 and b > a:
                        jpg = buffer[a:b+2]
                        nparr = np.frombuffer(jpg, np.uint8)
                        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                        if img is not None and img.size > 0:
                            cv2.imwrite(nombre_archivo, img)
                            return nombre_archivo
                        buffer = buffer[b+2:]
        except Exception:
            pass

        # 3. Fallback controlado con OpenCV VideoCapture si los métodos HTTP directos no respondieron
        try:
            cap = cv2.VideoCapture(stream_url)
            if cap.isOpened():
                ret, frame = cap.read()
                cap.release()
                if ret and frame is not None and frame.size > 0:
                    cv2.imwrite(nombre_archivo, frame)
                    return nombre_archivo
        except Exception:
            pass

        return None

    def capturar_tres_fotos(self, detener_evento, en_blanco_y_negro=True):
        frames = []
        posiciones = ['izquierda', 'centro', 'derecha']
        carpeta_exploracion = os.path.join("capturas", "exploracion")
        os.makedirs(carpeta_exploracion, exist_ok=True)
        
        try:
            for i, pos in enumerate(posiciones):
                if detener_evento.is_set():
                    return None
                self.controlador.mover_camara(pos)
                if ROBOT_BACKEND == "physical":
                    # Margen extra para el giro suave físico (1100ms) del servo 23
                    time.sleep(0.55)
                nombre = os.path.join(carpeta_exploracion, f"imagen_{i+1}.jpg")
                
                ruta = self.tomar_foto(nombre)
                if not ruta:
                    print(f"⚠️ Fallo al capturar {pos}. Reintentando en 0.5s...")
                    time.sleep(0.5)
                    ruta = self.tomar_foto(nombre)
                    
                if ruta:
                    img = cv2.imread(ruta)
                    if img is not None:
                        img_resized = cv2.resize(img, (320, 240))
                        frames.append(img_resized)
                    time.sleep(0.2)
                else:
                    print(f"❌ Abortando escaneo: Imposible capturar vista {pos}.")
                    return None

            if len(frames) == 3 and not detener_evento.is_set():
                panorama = cv2.hconcat(frames)
                
                if en_blanco_y_negro:
                    # Modo exploración: contraste alto en escala de grises para resaltar suelo y obstáculos
                    panorama_gris = cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY)
                    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
                    panorama_filtrado = clahe.apply(panorama_gris)
                    panorama_procesado = cv2.cvtColor(panorama_filtrado, cv2.COLOR_GRAY2BGR)
                else:
                    # Modo descripción: imagen natural a todo color para percepción real del entorno
                    panorama_procesado = panorama
                
                # Redimensionar el mosaico panorámico a un formato eficiente (480x160)
                # sin agregar bordes negros artificiales, reduciendo drásticamente los tokens visuales
                panorama_optimizado = cv2.resize(panorama_procesado, (480, 160))
                
                panorama_path = os.path.join(carpeta_exploracion, "panorama.jpg")
                cv2.imwrite(panorama_path, panorama_optimizado)
                return panorama_path
            return None
            
        finally:
            self.controlador.mover_camara('centro')
            for i in range(1, 4):
                temp_img = os.path.join(carpeta_exploracion, f"imagen_{i}.jpg")
                if os.path.exists(temp_img):
                    try:
                        os.remove(temp_img)
                    except Exception:
                        pass

    @staticmethod
    def convertir_imagen_a_base64(ruta_imagen):
        with open(ruta_imagen, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
