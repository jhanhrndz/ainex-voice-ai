import os

# =========================================================
# CONFIGURACIÓN PRINCIPAL
# =========================================================

NOMBRE_ROBOT = "Nelson"        # Cambiar nombre del robot 
WAKE_WORD_THRESHOLD = 70       # score mínimo (0-100) de similitud para aceptar el wake word

MODEL_SIZE = "small"           # "small", "medium", "large-v3-turbo" — ajusta según tu benchmark de latencia
COMPUTE_TYPE = "float16"       # float16 en GPU CUDA para máxima aceleración de núcleos Tensor
DEVICE_WHISPER = "cuda"        # Intentar ejecutar en GPU por defecto con fallback a CPU

INTENT_THRESHOLD = 75          # score mínimo para aceptar una intención
AMBIGUEDAD_MARGEN = 8          # si el 2do mejor candidato está a menos de esto del 1ro -> ambiguo
PARAR_THRESHOLD = 70           # con fuzz.ratio sobre texto ya limpio de wake word, este umbral es más seguro

NO_SPEECH_PROB_MAX = 0.6       # filtro de confianza Whisper: por encima de esto, probablemente no hay voz
AVG_LOGPROB_MIN = -1.0         # por debajo de esto, la transcripción es poco confiable

SAMPLE_RATE = 16000
VAD_FRAME_SAMPLES = 512        # 32ms a 16kHz — tamaño de chunk requerido por Silero VAD
MAX_DURACION_SEGMENTO_SEG = 7.0  # corte forzado si el VAD no detecta silencio limpio (ruido/voces cruzadas)
GOOGLE_TIMEOUT_SEG = float(os.environ.get("GOOGLE_TIMEOUT_SEG", "1.8"))  # techo ágil (Google responde ~0.7-1.1s si hay ruta; evita bloqueos de 7s en doble red)
MAX_ANTIGUEDAD_SEGMENTO_SEG = 6.0  # si un segmento lleva más de esto en cola sin procesar, se descarta

# Control de reconocimiento de voz en la nube (Google Speech API)
# 'auto': usa Google si hay internet, y conmuta automáticamente a Whisper local sin errores ni demoras si no hay conexión
# 'offline' / False: desactiva Google Speech para operar 100% en local sin consultar servidores externos
HABILITAR_GOOGLE_SPEECH = os.environ.get("HABILITAR_GOOGLE_SPEECH", "auto").lower() not in ("false", "0", "no", "offline")

INITIAL_PROMPT = (
    f"{NOMBRE_ROBOT}, saluda, baila, patea, camina, adelante, atrás, "
    "izquierda, derecha, explora, navega, describe, qué ves, "
    "para, detente, alto, firmes, listo, levántate, mano, alza"
)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5vl:3b"

# Selección de backend: 'physical' (por defecto) o 'simulation'
ROBOT_BACKEND = os.environ.get("ROBOT_BACKEND", "physical").lower()

# Backend de profundidad monocular para exploración autónoma RL ("Nelson, explora")
# Opciones: "depth_anything_metric" (por defecto: Depth-Anything-V2-Metric-Hypersim-Small, ~200 ms CPU, 0 VRAM)
#           "depth_anything_relative" (Depth-Anything-V2-Small relativo calibrado)
#           "midas_orion" (~90 ms CPU, 0 VRAM)
DEPTH_BACKEND = os.environ.get("DEPTH_BACKEND", "depth_anything_metric").lower()
DEPTH_DEVICE = os.environ.get("DEPTH_DEVICE", "auto").lower()  # "auto" (CUDA->DML->CPU), "cuda", "cpu"
EXPLORE_SHOW_HUD = os.environ.get("EXPLORE_SHOW_HUD", "1").lower() not in ("0", "false", "no")
EXPLORE_HUD_HEATMAP = os.environ.get("EXPLORE_HUD_HEATMAP", "1").lower() not in ("0", "false", "no")
CAMERA_PORT = int(os.environ.get("CAMERA_PORT", "8080"))
CAMERA_TOPIC = os.environ.get("CAMERA_TOPIC", "/camera/image_raw")
MAX_FRAME_AGE_S = float(os.environ.get("MAX_FRAME_AGE_S", "1.2"))

if ROBOT_BACKEND == "simulation":
    DIR_IP = "127.0.0.1"
    ROBOT_PORT = int(os.environ.get("ROBOT_PORT", "9000"))
else:
    DIR_IP = os.environ.get("ROBOT_IP", "192.168.149.1")
    ROBOT_PORT = int(os.environ.get("ROBOT_PORT", "9000"))

# Control de inactividad para vigilancia facial
TIEMPO_INACTIVIDAD_MAX = 45 #Segundos
