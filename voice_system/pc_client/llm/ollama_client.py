import os
import requests
from config.settings import OLLAMA_URL, MODEL_NAME

# Política VRAM v2.1: Ollama se usa exclusivamente bajo demanda en "describe"
# y libera su VRAM al terminar (`keep_alive="0"`) para dejar la GPU libre al pipeline RL/Depth.
OLLAMA_DESCRIBE_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "0")


class OllamaClient:
    def __init__(self):
        self.url = OLLAMA_URL
        self.model = MODEL_NAME

    def precalentar_modelo(self, keep_alive="2m"):
        """
        Precarga bajo demanda del modelo VLM (se llama en segundo plano al iniciar 'describe'
        mientras Nelson gira la cabeza tomando las 3 fotos, ocultando la latencia de carga).
        """
        print(f"🔥 Cargando bajo demanda {self.model} en GPU para 'describe'...")
        pixel_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAAXNSR0IArs4c6QAAAARnQU1BAACxjwv8YQUAAAAJcEhZcwAADsMAAA7DAcdvqGQAAAANSURBVBhXY3jP4PgfAAWpA61iN1YmAAAAAElFTkSuQmCC"
        payload = {
            "model": self.model,
            "prompt": "ok",
            "images": [pixel_b64],
            "stream": False,
            "keep_alive": keep_alive,
            "options": {
                "num_ctx": 2048,
                "num_predict": 1,
            },
        }
        try:
            requests.post(self.url, json=payload, timeout=25)
        except Exception:
            pass

    def descargar_modelo(self, timeout=1.5):
        """Libera la VRAM descargando el modelo inmediatamente (keep_alive=0)."""
        try:
            requests.post(self.url, json={"model": self.model, "keep_alive": 0}, timeout=timeout)
            print(f"💤 VRAM liberada para {self.model}.")
        except Exception:
            pass

    def consultar(self, prompt, imagen_base64, temperature=0.0, num_predict=10, stop=None, keep_alive=None):
        if stop is None:
            stop = ["\n", "."]
        eff_keep_alive = OLLAMA_DESCRIBE_KEEP_ALIVE if keep_alive is None else keep_alive

        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [imagen_base64] if imagen_base64 else [],
            "stream": False,
            "keep_alive": eff_keep_alive,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
                "num_ctx": 2048,
                "stop": stop,
            },
        }
        try:
            response = requests.post(self.url, json=payload, timeout=45)
            if response.status_code == 200:
                return response.json().get("response", "").strip()
            print(f"⚠️ Ollama respondió código {response.status_code}: {response.text[:200]}")
            return "error"
        except requests.exceptions.Timeout:
            print(f"⚠️ {self.model} tardó más de 45s. ¿Está corriendo Ollama?")
            return "error"
        except requests.exceptions.ConnectionError:
            print("⚠️ No se pudo conectar a Ollama. ¿Está encendido?")
            return "error"
        except Exception as e:
            print(f"⚠️ Error inesperado consultando Ollama: {e}")
            return "error"

    def identificar_persona(self, imagen_base64):
        """Modo describe: descripción concisa en español (1 oración) con descarga automática de VRAM al terminar."""
        prompt = (
            "Describe en una sola oración concisa, natural y directa en español lo que observas al frente. "
            "Menciona personas, objetos principales o caminos despejados. No uses números ni viñetas."
        )
        try:
            print(f"🧠 Describiendo escena con {self.model} (VRAM bajo demanda)...")
            desc = self.consultar(
                prompt,
                imagen_base64,
                temperature=0.2,
                num_predict=45,
                stop=["\n", "###"],
                keep_alive=OLLAMA_DESCRIBE_KEEP_ALIVE,
            )

            if desc.startswith("[") and desc.endswith("]"):
                desc = "Veo el camino frente a mí con objetos en el entorno."
            return desc
        except Exception:
            return "error"
