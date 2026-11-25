import requests
import random
from config.settings import OLLAMA_URL, MODEL_NAME

class OllamaClient:
    def __init__(self):
        self.url = OLLAMA_URL
        self.model = MODEL_NAME

    def precalentar_modelo(self):
        """Carga el modelo y su codificador visual en VRAM para que la primera consulta sea inmediata."""
        print(f"🔥 Pre-calentando modelo {self.model} en GPU...")
        pixel_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAAXNSR0IArs4c6QAAAARnQU1BAACxjwv8YQUAAAAJcEhZcwAADsMAAA7DAcdvqGQAAAANSURBVBhXY3jP4PgfAAWpA61iN1YmAAAAAElFTkSuQmCC"
        payload = {
            "model": self.model,
            "prompt": "ok",
            "images": [pixel_b64],
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "num_ctx": 2048,
                "num_predict": 1
            }
        }
        try:
            requests.post(self.url, json=payload, timeout=30)
            print(f"✅ Modelo {self.model} precargado en VRAM y listo para responder.\n")
        except Exception:
            print(f"⚠️ No se pudo pre-calentar {self.model}. El primer escaneo tardará más.\n")

    def descargar_modelo(self):
        """Libera la VRAM descargando el modelo al salir."""
        try:
            requests.post(self.url, json={"model": self.model, "keep_alive": 0}, timeout=5)
            print(f"💤 VRAM liberada para {self.model}.")
        except Exception:
            pass

    def consultar(self, prompt, imagen_base64, temperature=0.0, num_predict=10, stop=None, keep_alive="30m"):
        if stop is None:
            stop = ["\n", "."]
            
        payload = {
            "model": self.model,
            "prompt": prompt,
            "images": [imagen_base64] if imagen_base64 else [],
            "stream": False,
            "keep_alive": keep_alive,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
                "num_ctx": 2048,
                "stop": stop
            }
        }
        try:
            response = requests.post(self.url, json=payload, timeout=45)
            if response.status_code == 200:
                return response.json().get("response", "").strip()
            print(f"⚠️ Ollama respondió código {response.status_code}: {response.text[:200]}")
            return "error"
        except requests.exceptions.Timeout:
            print(f"⚠️ {self.model} tardó más de 45s. ¿Está cargado el modelo?")
            return "error"
        except requests.exceptions.ConnectionError:
            print("⚠️ No se pudo conectar a Ollama. ¿Está encendido?")
            return "error"
        except Exception as e:
            print(f"⚠️ Error inesperado consultando Ollama: {e}")
            return "error"

    def preguntar_direccion(self, imagen_base64):
        """Modo exploración: perfil estricto y ultrarrápido (<1s) que responde sólo 1 palabra."""
        prompt = (
            "This image is a panoramic view divided into three sections: Left, Center, and Right. "
            "Look at the floor. Find the section that has the widest, deepest, and clearest open floor space "
            "to walk safely without hitting any obstacles. "
            "Answer ONLY with one word: left, center, or right."
        )
        try:
            print(f"🧠 Analizando entorno con {self.model}...")
            # Perfil estricto: temperature 0.0, max 5 tokens, parada inmediata en puntuación o espacio
            respuesta = self.consultar(
                prompt, 
                imagen_base64, 
                temperature=0.0, 
                num_predict=5, 
                stop=["\n", ".", ",", " "],
                keep_alive="30m"
            ).lower()
            
            print(f"🧠 [Visión IA]: \"{respuesta}\"")
            
            if respuesta == "error" or not respuesta:
                return "error"
                
            for c in [".", ",", '"', "'", "\n", "`"]:
                respuesta = respuesta.replace(c, "")
                
            if "center" in respuesta or "forward" in respuesta:
                return "adelante"
            elif "left" in respuesta:
                return "izquierda"
            elif "right" in respuesta:
                return "derecha"
            elif "back" in respuesta or "backward" in respuesta:
                return "atras"
                
            return random.choice(["izquierda", "derecha"]) # Fail-safe
        except Exception:
            return "error"

    def identificar_persona(self, imagen_base64):
        """Modo describe: descripción concisa y natural en español (1 oración, ~2-3s de inferencia)."""
        prompt = (
            "Describe en una sola oración concisa, natural y directa en español lo que observas al frente. "
            "Menciona personas, objetos principales o caminos despejados. No uses números ni viñetas."
        )
        try:
            print(f"🧠 Describiendo escena con {self.model}...")
            # Perfil conciso y ágil: 45 tokens máximos, corte en punto o salto de línea
            desc = self.consultar(
                prompt, 
                imagen_base64, 
                temperature=0.2, 
                num_predict=45, 
                stop=["\n", "###"],
                keep_alive="30m"
            )
            
            if desc.startswith("[") and desc.endswith("]"):
                desc = "Veo el camino frente a mí con objetos en el entorno."
            return desc
        except Exception:
            return "error"
