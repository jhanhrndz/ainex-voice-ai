# Shared: Contratos y Artefactos Compartidos

Este directorio centraliza los contratos de hardware, especificaciones cinemáticas y artefactos entrenados que son compartidos entre el **Subsistema de Voz e Interacción (`voice_system/`)** y el **Subsistema de Simulación y RL (`rl_simulation/`)**.

---

## Estructura de Directorios

```
shared/
├── configs/
│   ├── hardware_limits.yaml    # Límites físicos, pulsos, torques y velocidades de los servomotores LX-16A
│   └── postures.yaml           # Definición canónica de posturas base ('walk_ready', 'stand', 'rest')
├── models/
│   └── .gitkeep                # Directorio de destino para las políticas entrenadas (ej. ainex_bipedal_policy.onnx)
└── README.md
```

---

## Principio de Interoperabilidad (Contract-Driven)

1. **Configuraciones de Hardware Únicas:**  
   Los límites mecánicos y posturas de calibración cero se definen una sola vez en `shared/configs/`. Tanto los scripts cinemáticos de `voice_system/robot_embedded/` como los adaptadores de `rl_simulation/core/pulse_adapter.py` leen esta fuente de verdad.
2. **Puente de Modelos ONNX:**  
   Cuando una política de locomoción o equilibrio por RL es entrenada y validada en `rl_simulation/`, el exportador guarda la red en `shared/models/ainex_bipedal_policy.onnx`. El servidor embebido en `voice_system/robot_embedded/` carga este archivo mediante ONNX Runtime para ejecutar la marcha sobre el robot físico real.
