# Hoja de Ruta Maestra: Fase de Entrenamiento por Aprendizaje por Refuerzo (RL)

**Proyecto:** AiNex Nelson 24-DOF Humanoid Robot (`ainex-voice-ai`)  
**Laboratorio:** AudacIA Lab — Universidad Simón Bolívar  
**Simulador Físico:** MuJoCo 4.0 (`sim_mujoco/assets/ainex.xml`)  
**Framework de RL:** Gymnasium (Farama Foundation) + Stable-Baselines3 (PPO directo en Python)  
**Herramientas de Soporte:** TensorBoard (Telemetría), Optuna (Optimización condicional de rescate)  
**Hardware Objetivo de Entrenamiento:** Intel Core i5-10300H (4 cores / 8 threads), 24 GB RAM, GTX 1650 Ti (4GB)  
**Hardware de Despliegue Físico:** Raspberry Pi 4B (ARM Cortex-A72, ROS Noetic, ONNX Runtime)  
**Estado:** Documento vivo de referencia técnica y metodológica  

---

## 1. Visión General de la Arquitectura de Entrenamiento

El sistema adopta una arquitectura de **paralelismo de datos para una sola política centralizada** mediante `SubprocVecEnv` distribuido sobre los 4 núcleos físicos de la CPU:

```
┌────────────────────────────────────────────────────────────────────────┐
│                   STABLE-BASELINES3 + PPO DIRECTO                      │
│         (Política central Actor-Critic en PyTorch sobre GPU)           │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Sincroniza pesos y acciones
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                SubprocVecEnv (Vectorizador de Procesos)                │
│             Distribuye 4 simulaciones entre núcleos físicos            │
└──────┬────────────────────┬────────────────────┬───────────────────┬───┘
       │                    │                    │                   │
       ▼                    ▼                    ▼                   ▼
┌──────────────┐     ┌──────────────┐     ┌──────────────┐    ┌──────────────┐
│   Robot 1    │     │   Robot 2    │     │   Robot 3    │    │   Robot 4    │
│ Núcleo Fís 0 │     │ Núcleo Fís 1 │     │ Núcleo Fís 2 │    │ Núcleo Fís 3 │
│ MuJoCo + Gym │     │ MuJoCo + Gym │     │ MuJoCo + Gym │    │ MuJoCo + Gym │
└──────────────┘     └──────────────┘     └──────────────┘    └──────────────┘
       ▲                    ▲                    ▲                   ▲
       └────────────────────┴──────────┬─────────┴───────────────────┘
                                       │ 4 experiencias concurrentes
                                       ▼
                     [ Telemetría en Vivo: TensorBoard ]
                                       │
                      (Si la política se estanca / desbalancea)
                                       ▼
                     [ Poda y Ajuste Fino: OPTUNA STUDY ]
```

---

## 2. Decisiones Técnicas del Stack

1. **Stable-Baselines3 Puro (Sin CLI rígido de RL Zoo):**  
   Se utiliza directamente la API de Python de SB3 mediante scripts estructurados (`train_ppo.py`). Esto elimina la obligación de empaquetar y registrar entornos en Gymnasium, otorga control total para depurar errores de MuJoCo en línea y permite inyectar búfers de latencia UART sin restricciones.
2. **Descarte de SB3-Contrib (Sin LSTMs):**  
   No se emplean redes recurrentes (`RecurrentPPO`). La dependencia temporal se modela mediante un **búfer de historial de observaciones** ($a_{t-1}$, velocidades pasadas), permitiendo que un MLP clásico aprenda la inercia, entrenando $3\times$ más rápido y garantizando exportación directa a ONNX.
3. **Optuna como Herramienta Condicional de Rescate y Afinación:**  
   Optuna **no se ejecuta a ciegas desde el inicio**. Se entrena primero una política base con hiperparámetros estándar. Si el robot camina estable, se pasa directo a despliegue. Si la política se desbalancea o se estanca por conflicto entre términos de recompensa, se activa Optuna para buscar los pesos óptimos automáticamente con poda temprana (*pruning*).
4. **Vectorización a 4 Trabajadores (`n_envs = 4`):**  
   Configuración óptima para el procesador i5-10300H (1 trabajador por núcleo físico), dejando los hilos lógicos libres para el SO, PyTorch y TensorBoard.

---

## 3. Estado Crítico: Diseño de Recompensas y Prevención de "Reward Hacking"

En robótica bípeda con aprendizaje por refuerzo, el **Reward Hacking** (cuando el agente explota vacíos matemáticos en la función de recompensa para acumular puntos sin realizar la tarea física real) es la causa número uno de fracaso Sim-to-Real.

### 3.1. Taxonomía de Hacks Identificados en Humanoides y su Mitigación

| Hack de Recompensa Típico | Comportamiento Patológico del Robot | Causa en la Función de Recompensa | Mecanismo de Mitigación Obligatorio |
|---|---|---|---|
| **1. El Congelamiento (*Freezing / Lazy Agent*)** | El robot se queda inmóvil en el lugar para no arriesgarse a caer. | Bono de supervivencia plano ($+1.0$) demasiado alto frente al premio por avanzar. | Condicionar el bono de supervivencia a que la velocidad $v_x > 0.05\text{ m/s}$ y el torso esté erguido ($z > 0.18\text{ m}$). |
| **2. El Temblor de Alta Frecuencia (*Jittering*)** | Los servomotores vibran a 50 Hz sin desplazarse, quemando engranajes. | Recompensas basadas en aceleraciones instantáneas o falta de costo de suavidad. | Penalización estricta de derivada de acción: $C_{smooth} = \|a_t - a_{t-1}\|^2 + \|a_t - 2a_{t-1} + a_{t-2}\|^2$. |
| **3. El Salto Suicida (*Diving / Forward Leap*)** | El robot se lanza de cabeza hacia adelante justo antes de que el episodio termine. | La recompensa de avance $v_x$ lineal no tiene penalización de inclinación de torso. | Función de velocidad acoplada a postura: $R_{vel} = v_x \cdot \cos(\theta_{pitch}) \cdot \cos(\theta_{roll})$. |
| **4. El Arrastre de Pies (*Foot Dragging*)** | El robot arrastra los pies sin levantarlos del suelo, como patinando. | No hay premio por despeje vertical de la fase de oscilación (*foot clearance*). | Bonificar altura del pie en fase de oscilación ($z_{foot} > 0.015\text{ m}$) y penalizar fuerzas de fricción tangenciales mientras el pie se mueve. |
| **5. La Sentadilla Extrema (*Crouch Walking*)** | Camina con las rodillas hiperflexionadas pegado al suelo para bajar el centro de masa. | No se penaliza la flexión excesiva ni la desviación de la altura natural. | Penalización exponencial por alejarse de la altura calibrada $z_{walk\_ready} = 0.207\text{ m}$ y terminación si $z < 0.16\text{ m}$. |

### 3.2. Formulación Matemática de la Función de Recompensa Robusta ($R_t$)

$$R_t = R_{progreso} + R_{postura} + R_{supervivencia} - C_{esfuerzo} - C_{suavidad} - C_{impacto}$$

1. **Término de Progreso Acoplado:**
   $$R_{progreso} = \exp\left(-\frac{(v_{x, actual} - v_{target})^2}{2\sigma_v^2}\right) \cdot \max(0, \cos(\theta_{pitch}))$$
2. **Término de Altura y Postura Erguida:**
   $$R_{postura} = \exp\left(-\frac{(z_{torso} - 0.207)^2}{2\sigma_z^2}\right) \cdot \exp\left(-\frac{\theta_{roll}^2 + \theta_{pitch}^2}{2\sigma_\theta^2}\right)$$
3. **Bono de Vida Condicionado:**
   $$R_{supervivencia} = \begin{cases} +1.0 & \text{si } z_{torso} > 0.18\text{ m y } |v_x| > 0.03\text{ m/s} \\ 0.0 & \text{en caso contrario} \end{cases}$$
4. **Penalización Cuadrática de Par en Servomotores LX-16A:**
   $$C_{esfuerzo} = w_\tau \sum_{i=1}^{12} \left(\frac{\tau_i}{\tau_{max, i}}\right)^2$$
5. **Penalización de Cambio Brusco de Acción (Protege la Mecánica):**
   $$C_{suavidad} = w_s \|a_t - a_{t-1}\|^2$$

### 3.3. Protocolo de Auditoría de Recompensas en TensorBoard
Para detectar hacks antes de que se consoliden en la red neuronal:
- **Prohibido graficar solo la recompensa total ($R_t$).**
- En `ainex_bipedal_env.py` se registran métricas independientes en el diccionario `info`:
  `reward_vel`, `reward_posture`, `cost_torque`, `cost_smooth`, `torso_height_mean`.
- Si `reward_vel` sube pero `torso_height` cae en picada, o si `cost_smooth` explota, se detecta un hack de inmediato.

---

## 4. Hoja de Ruta Progresiva por Hitos

```mermaid
flowchart LR
    H1["Hito 1: Validación Canónica\n(Piloto con HumanoidStandup-v5\ny 4 entornos en SubprocVecEnv)"] --> H2["Hito 2: Entorno AiNex\n(AiNexBipedalEnv en Gymnasium\ncon ainex.xml y 42D obs)"]
    H2 --> H3["Hito 3: Baseline Individual\n(1 entrenamiento PPO completo\ncon auditoría anti-hacks)"]
    H3 --> H4["Hito 4: Decisión de Optuna\n(¿Camina estable? Si NO, Optuna\nbusca pesos y poda fallos)"]
    H4 --> H5["Hito 5: Sim-to-Real y ONNX\n(Exportar a Raspberry Pi 4B)"]
```

### Hito 1: Certificación de la Pila de Software con `HumanoidStandup-v5`
- Instalar dependencias en `sim_mujoco/.venv`.
- Ejecutar script piloto con 4 procesos concurrentes en `SubprocVecEnv`.
- Confirmar que TensorBoard grafica curvas de recompensa y que el visor de MuJoCo renderiza al humanoide.

### Hito 2: Construcción de `AiNexBipedalEnv` y Auditoría Cinemática
- Crear clase Gymnasium con las 42 observaciones propioceptivas y 12 acciones de pierna.
- Integrar postura `walk_ready`, límites de pulsos $[0, 1000]$ de servos LX-16A y búfer UART de 15 ms.
- Ejecutar pruebas con acciones aleatorias para certificar que no ocurren divergencias numéricas en MuJoCo.

### Hito 3: Entrenamiento de la Política Base (Baseline)
- Entrenar modelo PPO durante 300,000 pasos con la función de recompensa anti-hacks.
- Visualizar en 3D la marcha del robot y auditar los términos de recompensa en TensorBoard.

### Hito 4: Bifurcación de Decisión y Uso de Optuna
- **Criterio de Evaluación:**
  * Si el robot camina más de 8 segundos sin caer y con marcha fluida $\rightarrow$ **Se aprueba y se salta Optuna**.
  * Si el robot colapsa, vibra o hackea la recompensa $\rightarrow$ **Se ejecuta `tune_optuna.py`** con estudio bayesiano (10-15 trials con poda automática a los 30,000 pasos) para balancear $w_{vel}, w_{posture}, w_{s}$.

### Hito 5: Exportación a ONNX y Despliegue Físico
- Exportar la red Actor ganadora a `ainex_bipedal_policy.onnx`.
- Desplegar nodo de inferencia en la Raspberry Pi 4B de Nelson sobre ROS Noetic (< 2 ms de latencia por inferencia).
