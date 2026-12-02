# Resultados — entrenamiento del 28/11

Corridas: A0–A3 × semillas 0, 1, 2 con shaping `goal`, más A3 sin shaping (`none`) × 3.
2M pasos por corrida, 8 envs (resto igual a `configs/base.yaml`, commit `5ceac8d`).
Evaluación: 100 laberintos no vistos por modelo, acciones muestreadas.
`hidden` = marcas ocultas, `random` = marcas aleatorias (test causal, solo A2/A3).
Media ± desvío entre las 3 semillas. Se regenera con `python scripts/summarize.py runs`.

| exp | eval | n_seeds | success | steps_success | revisit_frac | write_rate | return_base |
|---|---|---|---|---|---|---|---|
| A0_goal | normal_model | 3 | 0.957 ± 0.009 | 36.889 ± 3.022 | 0.138 ± 0.002 | 0.000 ± 0.000 | 0.933 ± 0.011 |
| A1_goal | normal_model | 3 | 1.000 ± 0.000 | 25.927 ± 1.321 | 0.049 ± 0.003 | 0.000 ± 0.000 | 0.983 ± 0.001 |
| A2_goal | hidden_model | 3 | 0.907 ± 0.012 | 41.093 ± 6.926 | 0.185 ± 0.030 | 0.000 ± 0.000 | 0.882 ± 0.008 |
| A2_goal | normal_model | 3 | 0.963 ± 0.026 | 36.210 ± 3.561 | 0.114 ± 0.009 | 0.000 ± 0.000 | 0.940 ± 0.024 |
| A2_goal | random_model | 3 | 0.840 ± 0.042 | 40.417 ± 0.482 | 0.201 ± 0.025 | 0.000 ± 0.000 | 0.817 ± 0.041 |
| A3_goal | hidden_model | 3 | 0.977 ± 0.005 | 38.902 ± 2.287 | 0.111 ± 0.024 | 0.259 ± 0.155 | 0.951 ± 0.003 |
| A3_goal | normal_model | 3 | 0.977 ± 0.012 | 36.242 ± 5.218 | 0.125 ± 0.022 | 0.252 ± 0.166 | 0.953 ± 0.013 |
| A3_goal | random_model | 3 | 0.893 ± 0.038 | 43.051 ± 2.249 | 0.155 ± 0.012 | 0.269 ± 0.180 | 0.868 ± 0.038 |
| A3_none | hidden_model | 3 | 0.990 ± 0.000 | 27.869 ± 2.235 | 0.081 ± 0.005 | 0.003 ± 0.002 | 0.972 ± 0.001 |
| A3_none | normal_model | 3 | 0.990 ± 0.000 | 28.024 ± 1.656 | 0.079 ± 0.004 | 0.003 ± 0.002 | 0.972 ± 0.001 |
| A3_none | random_model | 3 | 0.867 ± 0.103 | 42.351 ± 0.953 | 0.161 ± 0.030 | 0.004 ± 0.004 | 0.842 ± 0.101 |

## Tiempos de entrenamiento (c2d-highcpu-32, 4 corridas en paralelo)

| Agente | min por corrida | pasos/s |
|---|---|---|
| A0 | 67–76 | 440–500 |
| A1 (LSTM) | 275–281 | ~120 |
| A2 | 78–85 | 393–426 |
| A3 (goal / none) | 74–84 | 398–452 |

Figuras: `figs/curvas.png` y `figs/entropia_bit.png` (`python scripts/plot_curves.py runs --out figs`).
Corridas completas (modelos, TensorBoard, CSV por paso, mapas): en el bucket del grupo, no en el repo.

## Réplica independiente (25–26/11)

Antes de la corrida de GCP se entrenó lo mismo por separado: A0–A3 × semillas 0, 1, 2, shaping `goal`,
2M pasos y 8 envs, en una VM spot `c2d-standard-16`. Esa corrida no incluyó la ablación sin shaping.
Las semillas y la config son las mismas, pero los resultados no coinciden bit a bit porque cambian el
hardware y el paralelismo. Tabla completa en [../results/results.md](../results/results.md); episodios,
resúmenes y mapas por corrida en [../results/runs/](../results/runs/). Los modelos no están en git.

| exp | eval | success | steps_success | revisit_frac | write_rate |
|---|---|---|---|---|---|
| A0_goal | normal | 0.980 ± 0.014 | 34.249 ± 1.362 | 0.101 ± 0.014 | — |
| A1_goal | normal | 0.997 ± 0.005 | 27.037 ± 3.509 | 0.054 ± 0.018 | — |
| A2_goal | normal | 0.953 ± 0.009 | 36.155 ± 2.763 | 0.111 ± 0.004 | — |
| A2_goal | hidden | 0.913 ± 0.025 | 40.532 ± 2.722 | 0.188 ± 0.006 | — |
| A2_goal | random | 0.843 ± 0.045 | 38.853 ± 1.653 | 0.207 ± 0.029 | — |
| A3_goal | normal | 0.950 ± 0.008 | 36.756 ± 2.185 | 0.128 ± 0.009 | 0.168 ± 0.178 |
| A3_goal | hidden | 0.970 ± 0.016 | 42.474 ± 1.407 | 0.143 ± 0.013 | 0.156 ± 0.177 |
| A3_goal | random | 0.713 ± 0.087 | 46.331 ± 2.276 | 0.195 ± 0.019 | 0.192 ± 0.169 |

Coincide con la corrida de GCP en lo cualitativo:
- A1 es el mejor agente: tiene más éxito y menos pasos y revisitas. Las marcas no superan a A0.
- Ocultar las marcas empeora a A2 (más revisitas, menos éxito). En A3 no baja el éxito, aunque los pasos aumentan.
- En A3, la tasa de escritura varía mucho entre semillas: 0,4 %, 41 % y 9 % en las semillas 0, 1 y 2.
  En la semilla 0, la entropía de la cabeza del bit colapsó a 0,03 durante el entrenamiento.

Tiempos (c2d-standard-16, 4 corridas en paralelo): ~2 h por corrida (~280 pasos/s); A1, ~6,5 h (~86 pasos/s).
