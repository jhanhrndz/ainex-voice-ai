# Subsistema 1: Control por Voz, Visión y Servidor Embebido (`voice_system/`)

Agrupa el cliente de IA en PC (`pc_client/`) y el servidor embebido en la Raspberry Pi 4B del robot físico **AiNex Nelson** (`robot_embedded/`).

> 📚 **Documentación completa centralizada en [`docs/`](../docs/README.md):**
> - [Arquitectura del Sistema v2.1](../docs/ARCHITECTURE.md)
> - [Manual de Uso y Catálogo de 25 Comandos de Voz](../docs/USER_GUIDE.md)
> - [Protocolo TCP/HTTP](../docs/COMMUNICATION_PROTOCOL.md) · [Referencia de API](../docs/API_REFERENCE.md) · [Guía de Despliegue](../docs/DEPLOYMENT_GUIDE.md)

---

## Estructura

```text
voice_system/
├── pc_client/
│   ├── config/                 # settings.py (v2.1) e intents.py (25 comandos)
│   ├── core/                   # audio_capture (Silero VAD), stt_engine (Whisper+Google 1.8s), nlp_engine, tts_engine, vigilancia_facial_yunet, find_ip
│   ├── llm/                    # ollama_client.py (qwen2.5vl:3b bajo demanda, solo 'describe', keep_alive="0")
│   ├── models/                 # face_detection_yunet_2023mar.onnx
│   ├── robot/                  # robot_client.py (TCP Keep-Alive + guardia loopback) y vision.py
│   └── main.py                 # Orquestador multihilo + integración Exploración RL + ExploreHUD
├── robot_embedded/
│   ├── custom_actions/         # 9 gestos Python dinámicos (guardia, victoria, aplauso, etc.)
│   ├── T800_gait_client.py     # Servidor TCP :9000 + VelSmoother + Guardia /imu + VelWatchdog 1.8s
│   └── ainex-gait.service      # Plantilla de unidad systemd (servicio real en Pi: nelson_control.service)
└── requirements_voice.txt
```

## Ejecución Rápida
- **Con robot físico Nelson:** `.\rl_simulation\scripts\run_voice_physical.ps1 -RobotIP 192.168.149.1`
- **Con Gemelo Digital MuJoCo:** `.\rl_simulation\scripts\run_voice_simulation.ps1 -UseRL -Obstacles -CameraPort 8085`
