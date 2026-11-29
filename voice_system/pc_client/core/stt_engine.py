import concurrent.futures
import os
import sys
import time
import numpy as np
import speech_recognition as sr
from config.settings import (
    MODEL_SIZE, DEVICE_WHISPER, COMPUTE_TYPE, SAMPLE_RATE,
    NO_SPEECH_PROB_MAX, AVG_LOGPROB_MIN, INITIAL_PROMPT,
    GOOGLE_TIMEOUT_SEG, HABILITAR_GOOGLE_SPEECH
)

# Configure NVIDIA CUDA / cuBLAS / cuDNN DLL search paths on Windows
_candidate_bases = [
    sys.prefix,
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'venv')),
    os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'sim_mujoco', '.venv')),
]
for _base in _candidate_bases:
    for _pkg in ('cublas', 'cudnn', 'cuda_nvrtc', 'cuda_runtime'):
        _bin_dir = os.path.join(_base, 'Lib', 'site-packages', 'nvidia', _pkg, 'bin')
        if os.path.isdir(_bin_dir):
            try:
                os.add_dll_directory(_bin_dir)
            except (AttributeError, OSError):
                pass
            if _bin_dir not in os.environ.get('PATH', ''):
                os.environ['PATH'] = _bin_dir + ';' + os.environ.get('PATH', '')

class STTEngine:
    def __init__(self):
        self.usar_whisper = False
        self.modelo_whisper = None
        self._recognizer_google = sr.Recognizer()
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)
        
        # Gestión de conectividad y fallback para Google Speech API
        self.google_habilitado = HABILITAR_GOOGLE_SPEECH
        self._ultimo_fallo_google = 0.0
        self._cooldown_google = 60.0  # Segundos de espera para reintentar Google tras fallo de red/DNS
        self._aviso_offline_mostrado = False

        self._cargar_whisper()

    def _cargar_whisper(self):
        try:
            from faster_whisper import WhisperModel
            try:
                self.modelo_whisper = WhisperModel(MODEL_SIZE, device=DEVICE_WHISPER, compute_type=COMPUTE_TYPE)
                print(f"[INFO] 🚀 Faster-Whisper cargado en GPU (NVIDIA CUDA, {MODEL_SIZE}, {COMPUTE_TYPE}).")
                self.usar_whisper = True
            except Exception as e_cuda:
                print(f"[ADVERTENCIA] ⚠️ GPU no disponible para Whisper ({e_cuda}). Activando fallback en CPU...")
                self.modelo_whisper = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
                print(f"[INFO] 🎙️ Faster-Whisper cargado en CPU ({MODEL_SIZE}, int8).")
                self.usar_whisper = True
        except Exception as e_import:
            print(f"[INFO] ⚠️ Error al importar Faster-Whisper: {e_import}")

    def _intentar_google(self, audio_bytes):
        if not self.google_habilitado:
            return ""
        if time.time() - self._ultimo_fallo_google < self._cooldown_google:
            return ""

        try:
            audio_data = sr.AudioData(audio_bytes, SAMPLE_RATE, 2)
            resultado = self._recognizer_google.recognize_google(audio_data, language='es-ES').lower().strip()
            if resultado and self._aviso_offline_mostrado:
                print("[INFO] 🌐 Conexión a internet restablecida: Google Speech reanudado.")
                self._aviso_offline_mostrado = False
            return resultado
        except sr.UnknownValueError:
            return ""
        except sr.RequestError as e_req:
            self._ultimo_fallo_google = time.time()
            if not self._aviso_offline_mostrado:
                print("[INFO] 🌐 Sin acceso a internet / DNS no disponible. Operando en modo local con Faster-Whisper.")
                self._aviso_offline_mostrado = True
            return ""
        except Exception:
            return ""

    def _intentar_whisper(self, audio_bytes):
        if not (self.usar_whisper and self.modelo_whisper):
            return ""
        audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        try:
            segmentos_gen, _info = self.modelo_whisper.transcribe(
                audio_np,
                language="es",
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
                initial_prompt=INITIAL_PROMPT,
            )
            partes_validas = []
            for seg in segmentos_gen:
                if seg.no_speech_prob > NO_SPEECH_PROB_MAX:
                    continue
                if seg.avg_logprob < AVG_LOGPROB_MIN:
                    continue
                partes_validas.append(seg.text)
            return " ".join(partes_validas).lower().strip()
        except Exception as e_whisper:
            err_msg = str(e_whisper)
            print(f"[WHISPER ERROR]: {err_msg}")
            if any(k in err_msg.lower() for k in ("cublas", "cuda", "cudnn", "driver")):
                print("[ADVERTENCIA] ⚠️ Fallo en GPU CUDA. Conmutando Faster-Whisper inmediatamente a CPU (int8)...")
                try:
                    from faster_whisper import WhisperModel
                    self.modelo_whisper = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
                    segmentos_gen, _info = self.modelo_whisper.transcribe(
                        audio_np,
                        language="es",
                        beam_size=1,
                        vad_filter=False,
                        condition_on_previous_text=False,
                        initial_prompt=INITIAL_PROMPT,
                    )
                    partes_validas = []
                    for seg in segmentos_gen:
                        if seg.no_speech_prob > NO_SPEECH_PROB_MAX:
                            continue
                        if seg.avg_logprob < AVG_LOGPROB_MIN:
                            continue
                        partes_validas.append(seg.text)
                    return " ".join(partes_validas).lower().strip()
                except Exception as e_cpu:
                    print(f"[ERROR] Reintento de Whisper en CPU falló: {e_cpu}")
            return ""

    @staticmethod
    def _es_parada_emergencia(texto: str) -> bool:
        """Detecta órdenes críticas de parada para retornar de inmediato sin esperar a Google."""
        if not texto:
            return False
        t = texto.lower()
        return any(k in t for k in ("para", "detente", "stop", "alto", "quieto"))

    def transcribir_audio(self, audio_bytes):
        t0 = time.time()
        duracion_audio = len(audio_bytes) / 2 / SAMPLE_RATE

        future_whisper = self._executor.submit(self._intentar_whisper, audio_bytes)

        # Solo someter a Google si está habilitado y fuera de período de enfriamiento por desconexión/timeout
        puede_usar_google = self.google_habilitado and (time.time() - self._ultimo_fallo_google >= self._cooldown_google)
        future_google = self._executor.submit(self._intentar_google, audio_bytes) if puede_usar_google else None

        texto = ""
        motor_usado = ""
        texto_whisper_listo = None

        if future_google is not None:
            # Carrera inteligente (doble red Wi-Fi Hotspot + cable internet):
            # 1) Si Whisper GPU (~0.35s) termina antes con orden de PARADA, retornar inmediatamente.
            # 2) Si Google responde dentro de GOOGLE_TIMEOUT_SEG (1.8s), priorizar Google.
            # 3) Si Google agota tiempo (ej. Windows enrutó DNS al Hotspot sin internet), activar
            #    enfriamiento de 60s y usar el resultado de Whisper sin bloquear 7 segundos.
            deadline = time.monotonic() + float(GOOGLE_TIMEOUT_SEG)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._ultimo_fallo_google = time.time()
                    if not self._aviso_offline_mostrado:
                        print(
                            f"[INFO] 🌐 Google Speech excedió {GOOGLE_TIMEOUT_SEG:.1f}s "
                            "(posible enrutamiento por Hotspot); usando Faster-Whisper local."
                        )
                        self._aviso_offline_mostrado = True
                    break

                pending = [f for f in (future_google, future_whisper) if not f.done()]
                if not pending:
                    break
                concurrent.futures.wait(
                    pending,
                    timeout=min(0.15, remaining),
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )

                if future_google.done():
                    try:
                        texto_google = future_google.result()
                        if texto_google:
                            texto = texto_google
                            motor_usado = "google"
                    except Exception:
                        pass
                    break

                if future_whisper.done() and texto_whisper_listo is None:
                    try:
                        texto_whisper_listo = future_whisper.result()
                    except Exception:
                        texto_whisper_listo = ""
                    if self._es_parada_emergencia(texto_whisper_listo):
                        texto = texto_whisper_listo
                        motor_usado = f"whisper[{MODEL_SIZE}]-emergencia"
                        break

        if not texto:
            if texto_whisper_listo is not None:
                texto_whisper = texto_whisper_listo
            else:
                try:
                    texto_whisper = future_whisper.result(timeout=5.0)
                except concurrent.futures.TimeoutError:
                    print("[WHISPER TIMEOUT]: no respondió en 5s.")
                    texto_whisper = ""
            if texto_whisper:
                texto = texto_whisper
                motor_usado = f"whisper[{MODEL_SIZE}]"

        latencia_total = time.time() - t0
        if motor_usado:
            motor_usado += f" (audio {duracion_audio:.1f}s, resp {latencia_total:.2f}s)"
        return texto, motor_usado
