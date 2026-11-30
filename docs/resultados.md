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
