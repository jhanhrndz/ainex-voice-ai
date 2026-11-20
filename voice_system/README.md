# Subsistema 1: Control por Comandos de Voz e Interacción Humano-Robot (HRI)

Este subsistema agrupa los componentes de software encargados de la captura acústica, reconocimiento de voz (ASR), comprensión de lenguaje natural (NLP), visión artificial y envío de comandos mecatrónicos por socket TCP hacia el robot humanoide **AiNex**.

---

## Estructura del Subsistema

```
voice_system/
├── pc_client/                  # Cliente principal ejecutado en el computador anfitrión (PC)
│   ├── config/                 # Configuración de red, intenciones de voz y parámetros generales
│   ├── core/                   # Captura de audio, VAD, ASR (Whisper), TTS y NLP (RapidFuzz)
│   ├── llm/                    # Cliente Ollama para inferencia multimodal (VLM)
│   ├── models/                 # Modelo ONNX de detección facial (YuNet)
│   ├── robot/                  # Cliente TCP de socket y recepción de streaming de cámara
│   ├── main.py                 # Orquestador interactivo multihilo en el PC
│   └── requirements.txt        # Dependencias específicas de pc_client
│
├── robot_embedded/             # Módulos desplegados en la Raspberry Pi 4B del robot
│   ├── custom_actions/         # Scripts de rutinas y ademanes corporales (saludo, reverencia, etc.)
│   ├── T800_gait_client.py     # Servidor TCP socket (puerto 9000) y despachador en cascada
│   └── ainex-gait.service      # Definición de daemon systemd para arranque automático
│
├── requirements_voice.txt      # Especificación completa de dependencias de voz
└── README.md
```

---

## Modo de Ejecución Rápida

1. **En la Raspberry Pi 4B (Robot):**
   ```bash
   sudo systemctl start ainex-gait.service
   ```
2. **En el Computador Anfitrión (PC):**
   ```powershell
   cd voice_system/pc_client
   python main.py
   ```
