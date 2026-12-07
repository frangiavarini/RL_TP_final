# Resultados sin imagen: grilla 2D y MiniWorld

El agente no ve la cámara. En cada paso solo sabe:

- en qué celda está y hacia dónde mira;
- si hay marca en su celda y en las 4 vecinas (adelante, izquierda, derecha, atrás);
- por cuáles de esas vecinas se puede pasar (paredes).

El objetivo solo se detecta al pisarlo. Sin shaping. Mismos agentes (A0 sin memoria, A1 LSTM, A2 marca fija, A3 marca aprendida) e hiperparámetros de PPO que en las corridas con imagen. 3 semillas por agente, evaluación en 100 laberintos no vistos.

## Grilla 2D (`MarkedGrid-v0`, `configs/grid.yaml`)

Laberinto de 9×9 celdas (mismo generador DFS que MiniWorld 3×3), movimiento por celdas, 100 pasos por episodio, 1M pasos de entrenamiento. Un agente que camina al azar llega el 31 % de las veces.

| agente | marcas | éxito | pasos (si llega) | % revisitadas | tasa de escritura |
|---|---|---|---|---|---|
| A0 | — | 0.437 ± 0.073 | 46.0 ± 2.6 | 0.538 ± 0.073 | — |
| A1 | — | 0.610 ± 0.043 | 40.0 ± 3.6 | 0.305 ± 0.032 | — |
| A2 | normales | **0.793 ± 0.090** | 40.6 ± 1.2 | 0.171 ± 0.058 | — |
| A2 | ocultas | 0.410 ± 0.062 | 39.6 ± 2.8 | 0.589 ± 0.057 | — |
| A2 | aleatorias | 0.250 ± 0.062 | 42.9 ± 2.0 | 0.732 ± 0.044 | — |
| A3 | normales | **0.667 ± 0.021** | 41.7 ± 4.8 | 0.299 ± 0.064 | 0.585 ± 0.028 |
| A3 | ocultas | 0.443 ± 0.176 | 38.2 ± 5.3 | 0.532 ± 0.139 | 0.590 ± 0.051 |
| A3 | aleatorias | 0.310 ± 0.078 | 43.3 ± 6.2 | 0.683 ± 0.076 | 0.590 ± 0.028 |

Acá las marcas sí se usan: si se las ocultamos a A2 o A3, el éxito cae al nivel de A0. A3 escribe en ~58 % de los pasos, sin importar si ve o no las marcas.

![](../figs/grid_resultados.png)
![](../figs/grid_curvas.png)
![](../figs/grid_entropia_bit.png)

## MiniWorld (`MarkedMaze-v0` con `obs_image: false`, `configs/miniworld_noimg.yaml`)

Mismo laberinto 3×3 de MiniWorld, mismo movimiento continuo del TP (girar 45° / avanzar 0,7), 300 pasos por episodio, 2M pasos de entrenamiento en GCP (`scripts/gcp/noimg_startup.sh`). Al azar llega el 49 %.

| agente | marcas | éxito | pasos (si llega) | % revisitadas | tasa de escritura |
|---|---|---|---|---|---|
| A0 | — | 0.833 ± 0.029 | 71.2 ± 3.3 | 0.253 ± 0.021 | — |
| A1 | — | 0.840 ± 0.057 | 71.4 ± 4.8 | 0.251 ± 0.045 | — |
| A2 | normales | 0.887 ± 0.009 | 76.3 ± 7.6 | 0.203 ± 0.025 | — |
| A2 | ocultas | 0.820 ± 0.022 | 86.2 ± 9.2 | 0.310 ± 0.039 | — |
| A2 | aleatorias | 0.713 ± 0.037 | 81.2 ± 1.2 | 0.361 ± 0.021 | — |
| A3 | normales | 0.833 ± 0.041 | 76.3 ± 5.9 | 0.266 ± 0.017 | 0.098 ± 0.070 |
| A3 | ocultas | 0.817 ± 0.029 | 77.3 ± 5.9 | 0.266 ± 0.019 | 0.057 ± 0.043 |
| A3 | aleatorias | 0.783 ± 0.017 | 80.5 ± 6.3 | 0.297 ± 0.016 | 0.121 ± 0.042 |

Todos aprenden (83–89 %), pero con 300 pasos la tarea se resuelve sin memoria: las marcas casi no cambian nada y A3 deja de escribir.

![](../figs/noimg_resultados.png)
![](../figs/noimg_curvas.png)
![](../figs/noimg_entropia_bit.png)

## Conclusión

Las marcas se usan solo cuando la tarea es difícil sin memoria (grilla con 100 pasos). Cuando el agente tiene pasos de sobra (MiniWorld con 300), no le hacen falta.

## Cómo reproducir

```bash
PYTHONPATH=. python train.py --agent A3 --seed 0 --config configs/grid.yaml --out runs_grid
PYTHONPATH=. python evaluate.py runs_grid/A3_none_s0 --mark-view hidden
PYTHONPATH=. python scripts/summarize.py runs_grid
PYTHONPATH=. python scripts/plot_bars.py runs_grid --out figs/grid_resultados.png --random 0.31
PYTHONPATH=. python scripts/plot_curves.py runs_grid --prefix grid_ --random 0.31
```

## Variantes de la grilla

Entrenamos A0 y A3 con tres semillas por variante y un millón de pasos
por modelo. Evaluamos en 100 laberintos de prueba por modelo y volvimos a
evaluar A3 con las marcas ocultas. El éxito se muestra como media ± desvío
entre semillas. En revisitas se muestra la media.

| Variante | Éxito A0 | Éxito A3 | Éxito A3 con marcas ocultas | Revisitas A0 | Revisitas A3 |
|---|---:|---:|---:|---:|---:|
| Grilla, 100 pasos | 43,7 ± 7,3 % | 66,7 ± 2,1 % | 44,3 ± 17,6 % | 53,8 % | 29,9 % |
| Grilla, 200 pasos | 70,7 ± 9,7 % | 91,0 ± 2,9 % | 66,7 ± 12,3 % | 50,1 % | 29,2 % |
| Egocéntrica, 100 pasos | 54,3 ± 1,9 % | 66,0 ± 3,3 % | 54,0 ± 2,9 % | 28,2 % | 17,8 % |
| Egocéntrica, 150 pasos | 66,7 ± 2,6 % | 79,3 ± 3,1 % | 59,7 ± 4,8 % | 33,3 % | 20,3 % |

A3 mantuvo su ventaja con el horizonte mayor y en las dos variantes
egocéntricas. Estas últimas cambian la orientación, los movimientos y el
marco de lectura de las marcas en conjunto. Los resultados describen
el efecto dentro de la grilla.

El script de corridas acepta los tres nombres de configuración:

```bash
EXPS="grid_200 grid_ego grid_ego_150" bash scripts/run_grid_hipotesis.sh
```
