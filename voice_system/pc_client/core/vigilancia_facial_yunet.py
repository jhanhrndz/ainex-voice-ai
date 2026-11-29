import os
import time
import cv2

CARPETA_VIGILANCIA = os.path.join("capturas", "vigilancia")
os.makedirs(CARPETA_VIGILANCIA, exist_ok=True)

# Tiempo de espera (en segundos) en cada posición para que la cámara se estabilice y la foto no salga borrosa
try:
    from config.settings import ROBOT_BACKEND as _ROBOT_BACKEND
except Exception:
    _ROBOT_BACKEND = "physical"
PAUSA_ESTABILIZACION_CAMARA = 0.95 if _ROBOT_BACKEND == "physical" else 0.5

# Ruta del modelo YuNet
DIRECTORIO_ACTUAL = os.path.dirname(os.path.abspath(__file__))
RUTA_YUNET = os.path.join(DIRECTORIO_ACTUAL, "..", "models", "face_detection_yunet_2023mar.onnx")

# Inicializacion del detector YuNet una sola vez al cargar el modulo
detector_yunet = None
try:
    if os.path.exists(RUTA_YUNET):
        detector_yunet = cv2.FaceDetectorYN.create(
            model=RUTA_YUNET,
            config="",
            input_size=(640, 480),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=5
        )
        print("[INFO] OpenCV YuNet inicializado correctamente para vigilancia facial.")
    else:
        print(f"[ALERTA] Modelo YuNet no encontrado en: {RUTA_YUNET}")
except Exception as e_yunet:
    print(f"[ERROR] No se pudo inicializar YuNet: {e_yunet}")


def detectar_rostro_en_imagen(ruta_imagen):
    """
    Detecta si existe al menos un rostro en la imagen usando YuNet.
    Retorna: (hay_rostro: bool, num_rostros: int, tiempo_ms: float)
    """
    global detector_yunet
    if detector_yunet is None or not os.path.exists(ruta_imagen):
        return False, 0, 0.0

    img = cv2.imread(ruta_imagen)
    if img is None:
        return False, 0, 0.0

    h, w, _ = img.shape
    detector_yunet.setInputSize((w, h))

    t_inicio = time.perf_counter()
    _, caras = detector_yunet.detect(img)
    t_ms = (time.perf_counter() - t_inicio) * 1000.0

    if caras is not None and len(caras) > 0:
        # Dibujar cuadro delimitador verde para depuracion visual
        for cara in caras:
            box = list(map(int, cara[:4]))
            confianza = cara[-1]
            cv2.rectangle(img, (box[0], box[1]), (box[0] + box[2], box[1] + box[3]), (0, 255, 0), 2)
            cv2.putText(
                img,
                f"Cara: {confianza:.2f}",
                (box[0], max(20, box[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )
        # Guardar imagen con anotaciones
        cv2.imwrite(ruta_imagen, img)
        return True, len(caras), t_ms

    return False, 0, t_ms


def ejecutar_ronda_vigilancia_yunet(controlador, funcion_tomar_foto, funcion_saludar, cancelar_evento=None):
    """
    Escaneo frame a frame ultrarrápido con OpenCV YuNet (<15 ms de inferencia).
    Evalúa las 3 posiciones (izquierda, centro, derecha) de forma cooperativa y cancelable.
    Si detecta un rostro en alguna posición, saluda manteniendo la vista en esa dirección y continúa la ronda.
    Garantiza que la cabeza siempre retorne a su posición frontal neutra.
    """
    posiciones = ['izquierda', 'centro', 'derecha']
    print('\n[REPOSO] Iniciando patrullaje facial con OpenCV YuNet...')

    try:
        if cancelar_evento and cancelar_evento.is_set():
            return None

        # Levantar la cabeza para buscar rostros
        controlador.inclinar_camara('arriba')
        time.sleep(PAUSA_ESTABILIZACION_CAMARA)

        for pos in posiciones:
            if cancelar_evento and cancelar_evento.is_set():
                print(f"[REPOSO] Patrullaje facial cancelado por actividad de voz.")
                break

            print(f'Mirando a la {pos}...')
            controlador.mover_camara(pos)

            # Pausa de estabilización mecánica para evitar fotos borrosas por movimiento
            time.sleep(PAUSA_ESTABILIZACION_CAMARA)

            if cancelar_evento and cancelar_evento.is_set():
                break

            nombre_temp = os.path.join(CARPETA_VIGILANCIA, f'vigilancia_{pos}.jpg')
            ruta = funcion_tomar_foto(nombre_temp)

            if cancelar_evento and cancelar_evento.is_set():
                break

            if not ruta:
                print(f"⚠️ [CÁMARA] No se pudo capturar foto en {pos}. Concluyendo patrullaje...")
                break

            hay_rostro, num_caras, ms = detectar_rostro_en_imagen(ruta)
            print(f"[YUNET]: {ms:.2f} ms | Rostros detectados: {num_caras}")

            if hay_rostro:
                print(f'Rostro detectado por YuNet en la posición: {pos}! Saludando hacia la {pos}...')
                funcion_saludar()
                # Rutina completa: saluda manteniendo la vista en esa posición y continúa la ronda
            else:
                print(f'    (Sin rostros en la {pos})')

    except Exception as e:
        print(f'[ERROR] Fallo en la ronda de vigilancia YuNet: {e}')

    finally:
        # Garantía absoluta de recentrado: la cabeza NUNCA queda volteada ni elevada
        try:
            controlador.centrar_cabeza(forzar=True)
            print('[REPOSO] Cabeza recentrada a postura base neutral.')
        except Exception as e_centrar:
            print(f'[ADVERTENCIA] No se pudo recentrar cabeza en salida: {e_centrar}')

    return None
