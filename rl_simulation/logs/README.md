# Estructura de Logs y Artefactos de Simulación RL (AiNex)

Este directorio centraliza los registros, checkpoints, telemetría y evidencias multimedia de las 3 tareas de aprendizaje por refuerzo del robot humanoide AiNex.

---

## 📁 Distribución de Carpetas

### 1. `checkpoints/`
Modelos entrenados (`.zip`) y estadísticas de normalización vectorial (`VecNormalize.pkl`):
- **`locomotion/`**: Marcha bípeda dinámica (PPO con Residual RL y balance de brazos).
- **`standup/`**: Auto-recuperación de caídas (Humanoid Standup desde posición prono y supino).
- **`navigation/`**: Navegación autónoma y evasión de obstáculos con escaneo LiDAR 2D.

### 2. `tensorboard/`
Eventos y curvas de aprendizaje en tiempo real para TensorBoard:
- **`locomotion/`**: Curvas de progreso forward, altura de torso, roll/pitch y recompensas de marcha.
- **`standup/`**: Curvas de elevación de torso y estabilidad en recuperación de caídas.
- **`navigation/`**: Curvas de evasión de colisiones, tasa de éxito y alcance de objetivos.

Para visualizar en TensorBoard:
```bash
tensorboard --logdir=rl_simulation/logs/tensorboard
```

### 3. `media/`
Archivos multimedia generados durante las evaluaciones visuales:
- `ainex_walking.gif`: Animación de la marcha bípeda con balance dinámico y postura natural de brazos.

### 4. `calibration_archive/`
Archivo histórico de calibración empírica sim-to-real y validación cinemática (fases 1 y 2):
- Renders comparativos de posturas (`stand_d6a`, `walk_ready`, `nelson_empirical`).
- Informes de verificación angular y dinámicas articulares.
