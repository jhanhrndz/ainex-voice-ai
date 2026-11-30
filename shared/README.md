# Contratos y Artefactos Compartidos (`shared/`)

Centraliza las especificaciones de hardware y posturas canónicas compartidas entre **`voice_system/`** y **`rl_simulation/`** para evitar dependencias circulares.

> 📚 Consulte la documentación completa en [`docs/KINEMATICS_AND_HARDWARE.md`](../docs/KINEMATICS_AND_HARDWARE.md) y [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md).

## Estructura

```text
shared/
├── configs/
│   ├── hardware_limits.yaml    # Límites físicos, pulsos [0, 1000] y mapeo de subsistemas 24-DOF
│   └── postures.yaml           # Posturas canónicas ('walk_ready', 'stand_neutral')
├── models/
│   └── .gitkeep                # Almacén de políticas exportadas a ONNX
└── README.md
```
