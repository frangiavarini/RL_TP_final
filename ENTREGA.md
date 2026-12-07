# TP final de Aprendizaje Reforzado

Estudiamos cuándo un agente puede mejorar su navegación usando marcas
que persisten en el laberinto. Comparamos PPO sin memoria, RecurrentPPO
con LSTM, PPO con marcado automático y PPO con escritura aprendida.

El código fuente del informe está en [informe/](informe/). La versión
final del informe se incorpora al cierre de la entrega.

## Experimentos y resultados

| Experimento | Código y configuración | Evidencia |
|---|---|---|
| MiniWorld con cámara, comparación de agentes y ablación de *shaping* | [Ambiente](marcas/env.py), [configuración base](configs/base.yaml), [corrida en GCP](scripts/gcp/train_startup.sh) | [Resultados y réplica](docs/resultados.md), [evaluaciones de la réplica](results/runs/), [curvas](figs/curvas.png) |
| Grilla 9×9 y MiniWorld sin cámara | [Ambiente de grilla](marcas/grid_env.py), [configuración de grilla](configs/grid.yaml), [configuración de MiniWorld](configs/miniworld_noimg.yaml) | [Protocolo y tablas](docs/resultados_sin_imagen.md), [grilla](figs/grid_resultados.png), [MiniWorld](figs/noimg_resultados.png) |
| Variantes del horizonte y movimiento egocéntrico en grilla | [Script](scripts/run_grid_hipotesis.sh), [200 pasos](configs/grid_200.yaml), [egocéntrica de 100 pasos](configs/grid_ego.yaml), [egocéntrica de 150 pasos](configs/grid_ego_150.yaml) | [Tabla y discusión](informe/secciones/desarrollo.tex#L220) |
| Diagnóstico de escritura y lectura de marcas | [Diagnóstico de memoria](experiments/memory_diagnostics/), [traza de lectura](experiments/miniworld_memory.py), [análisis por contexto](scripts/analyze_writes.py) | [Resultados del diagnóstico](experiments/memory_diagnostics/RESULTADOS.md), [análisis de escritura](docs/resultados.md), [traza y comparación](docs/diagnostico_sin_camara.md) |
| Controles de lectura de marcas vecinas | [Lectura de marcas](experiments/neighbor_marks/), [escritura aprendida](experiments/neighbor_writing/) | [Resultados de lectura](experiments/neighbor_marks/RESULTADOS.md), [resultados de escritura](experiments/neighbor_writing/RESULTADOS.md) |

La figura de la grilla muestra el laberinto completo y, al lado, la
información local que recibe la política. [Figura](figs/grilla_observacion.png)

## Reproducción

Instalar las [dependencias](requirements.txt) en un entorno virtual.
El comando siguiente reproduce el entrenamiento y las dos evaluaciones
de una semilla de A3 en la grilla sin cámara.

```bash
python train.py --agent A3 --seed 0 --config configs/grid.yaml --out runs_grid
python evaluate.py runs_grid/A3_none_s0 --mark-view normal
python evaluate.py runs_grid/A3_none_s0 --mark-view hidden
```

Las figuras de barras y observación se pueden regenerar desde el repositorio
con las tablas guardadas y el simulador.

```bash
python scripts/plot_bars.py --report docs/resultados_sin_imagen.md --environment grid --random 0.31 --out figs/grid_resultados.png
python scripts/plot_bars.py --report docs/resultados_sin_imagen.md --environment noimg --random 0.49 --out figs/noimg_resultados.png
PYTHONPATH=. python scripts/plot_grid_observation.py
```

MiniWorld requiere un contexto OpenGL para inicializarse. La guía de
operación describe el entrenamiento, la evaluación y el uso de Xvfb
en Linux. [Guía del repositorio](README.md)
