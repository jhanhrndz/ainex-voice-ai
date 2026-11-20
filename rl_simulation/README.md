# Subsistema 2: Gemelo Digital y Aprendizaje por Refuerzo (`rl_simulation/`)

Entorno aislado de simulación física en **MuJoCo 4.0** y pipeline de **Aprendizaje por Refuerzo (RL)** para el robot humanoide **Hiwonder AiNex (Nelson)** de 24 grados de libertad (24-DOF).

Este subsistema comprende:
1. **Gemelo Digital de Alta Fidelidad Física:** Modelo cinemático y dinámico exacto (`assets/ainex.xml`), mallas STL, adaptador de pulsos `[0, 1000]` a radianes y modelo dinámico de servomotores inteligentes serie LX-16A.
2. **Entornos de Aprendizaje por Refuerzo (Gymnasium):** Implementación de `AiNexBipedalEnv` bajo la API estándar de Gymnasium, con 42 observaciones propioceptivas y 12 acciones normalizadas para control de piernas.
3. **Pipeline de Entrenamiento PPO (Stable-Baselines3):** Vectorización en CPU con 4 procesos concurrentes (`SubprocVecEnv`), normalización con `VecNormalize`, monitoreo con TensorBoard y optimización de hiperparámetros condicional con Optuna.
4. **Exportación Sim-to-Real (ONNX):** Conversión de políticas entrenadas a formato ONNX para su ejecución directa sobre la Raspberry Pi 4B del robot real.
5. **Servidor Interactivo de Simulación:** Emulación de sockets TCP (puerto 9000) y streaming de cámara sintética HTTP (puerto 8080) para pruebas cerradas en loopback (`127.0.0.1`).

---

## Estructura del Directorio

```text
rl_simulation/
├── .venv/                         # Entorno virtual Python 3.13 aislado (MuJoCo, Torch, Gymnasium, SB3)
├── assets/                        # Modelos MuJoCo (ainex.xml, ainex.urdf, mallas STL, action_groups)
├── bridge/                        # Servidores mock TCP, cámara sintética y marcha analítica
├── config/                        # Parámetros de actuadores, calibración y selección de backend
├── core/                          # Adaptador de pulsos de servo y modelo físico de actuadores
├── docs/                          # Hoja de ruta técnica de entrenamiento y diseño de recompensas
├── logs/                          # Reportes de validación, curvas de TensorBoard y checkpoints
├── scripts/                       # Lanzadores interactivos, validación visual y reproducción
├── tests/                         # Suite de pruebas automatizadas de simulación e integración
├── requirements_rl.txt            # Dependencias aisladas del subsistema de simulación
└── README.md
```

---

## Documentación Clave
- **Hoja de Ruta de Entrenamiento:** `docs/hoja_de_ruta_entrenamiento_rl.md`
- **Requerimientos:** `requirements_rl.txt`
