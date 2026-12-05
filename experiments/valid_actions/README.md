# ¿Excluir movimientos imposibles permite aprender a navegar y usar marcas?

El lote anterior mostró éxito de 24–30% aun con información de paredes, frente a
32,5% de un control aleatorio que evita movimientos bloqueados. No se interpreta
esa diferencia pequeña como significancia estadística. El diagnóstico local de
las curvas y recorridos está en `results/wall_information/2026_12_05/`.

## Comparación predefinida

18 modelos: acciones `all`/`legal` × memoria `none`/`learned`/`auto_before` × semillas
0, 1 y 2. Un millón de transiciones por modelo (1.000.448 efectivas por los bloques
de PPO). Misma grilla 9×9, cuatro entornos, horizonte de 300 pasos, recompensa +1
solo al éxito, observación de siete valores con cuatro direcciones transitables,
arquitectura e hiperparámetros de `configs/base.yaml`.

Ambos brazos usan **MaskablePPO 2.9.2**. En `all`, la máscara permite todo; en
`legal`, solo permite direcciones transitables. Los dos valores del bit de escritura
siguen habilitados. Esto evita cambiar implementación de PPO entre brazos. La
máscara usa únicamente información local ya presente en la observación, nunca
el objetivo, historial o solución del laberinto. Se aplica al entrenar **y al evaluar**.

Referencia de implementación:
[documentación oficial de MaskablePPO](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html).
Es una intervención sobre las acciones disponibles; no se presenta como aprendizaje
de evitar paredes. PPO continúa aprendiendo la distribución entre acciones válidas.

Test nuevo y fijo: 200 episodios, ambiente 12.000.000–12.000.199 y muestreo de
acciones 13.000.000–13.000.199. Modelo final recargado, política estocástica, sin
selección de checkpoint. `normal` en todos; `hidden` en learned/auto_before;
`no_write` en learned. Total: 36 evaluaciones, 7.200 episodios, más dos controles
aleatorios de 200 episodios. Los controles usan el mismo conjunto de episodios.
No comparar estos porcentajes directamente con el test anterior sin aclarar el cambio.

El contraste principal es `legal` frente a `all` dentro de cada memoria. Luego
comparar memorias **dentro de legal**, contra aleatorio legal y con las intervenciones
hidden/no_write. Promedios y dispersión por semilla, sin confundir 600 episodios
con 600 entrenamientos independientes. Si solo alcanza al aleatorio legal, excluir
choques no habrá producido una estrategia de búsqueda mejor.

## Verificaciones y alcance

Los tests verifican que las máscaras no cambien dinámica/recompensas/escritura,
que los modelos recargados no choquen bajo ninguna intervención y que las
probabilidades iniciales con máscara toda verdadera coincidan con PPO ordinario.
Se comprueba el buffer real de MaskablePPO: un truncamiento conserva
`r + gamma * V(observacion_final)`; un terminal verdadero no agrega bootstrap.
Esto conecta con PPO, observación parcial y evaluación controlada vistos en la materia.

Referencias verificadas en los materiales locales de la materia (numeración PDF):
`Clase 3 - Bases del RL`, p. 7 (POMDP); `Clase 10 - Gradientes de política avanzados`,
p. 19 (PPO); `Clase 12,13 - Exploración`, p. 2 (dificultad de atribuir recompensa
lejana a acciones), pp. 12 y 35 (bonos por exploración). Estas últimas motivan una
posible prueba posterior; **este lote no añade ningún bono**. La exclusión de acciones
es un control de ingeniería documentado con SB3-Contrib, no se afirma que sea un
método enseñado en esas diapositivas.

El resultado original 67%/44% sigue sin implementación identificada al revisar
las ramas remotas el 5/12. La única incorporación de `experiments/grid_memory.py`
en el historial es `9764d31`, de Fran. No es una réplica del resultado de Anita.

## Ejecución y límites

`python -m experiments.valid_actions.suite --out runs/valid_actions/batch --workers 4`

La suite no sobreescribe directorios. Primero realiza dos smoke tests y estima
duración; no lanza la matriz si excede 90 minutos. En GCP tiene timeout interno
de 90 minutos y apagado externo de dos horas, sin reinicio automático. Reutiliza
la VM CPU `rl-memory-pilot` y respalda periódicamente en el prefijo independiente
`gs://rl-memoria-td-20261202-artifacts/valid-20261205/`.
Al finalizar o fallar sube estado y se apaga. No necesita chat ni PC abierta.

```powershell
gcloud storage rsync -r gs://rl-memoria-td-20261202-artifacts/valid-20261205 runs/valid_actions/cloud_20261205
```

Consultar `exit.json` (código 0), `runs/batch/status.json` (complete y 18 trabajos
correctos) y `tests.log`. La detención por presupuesto o un trabajo fallido se
informan como lote incompleto, nunca como resultado negativo de aprendizaje.

## Lanzamiento verificado

Código congelado `a887f73`; VM iniciada el 5/12/2026 a las 10:57:56 de Argentina.
Corte externo a las 12:57:56. Los **53 tests en Linux** pasaron en 27,85 segundos.
Los dos smoke tests completaron 16.384 pasos y la suite estimó preventivamente
2.708 segundos (45 minutos), por debajo de su límite. El resultado de la matriz
se debe consultar en el estado del bucket; un lanzamiento correcto no implica
que los 18 modelos hayan finalizado.
