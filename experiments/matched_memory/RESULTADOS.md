# Resultado del lote del 04/12, verificado el 05/12/2026

**Terminó completo y sin errores.** Las 24 corridas completaron 1.000.448 transiciones
cada una (24.010.752 en total), 48 evaluaciones y 9.600 episodios. Se suman 400 episodios
de políticas aleatorias, separados de los entrenamientos. Pasaron 37 tests en Linux.
El proceso dejó `exit_code: 0` y la VM se apagó el 04/12 a las **19:59:48 de Argentina**,
unos 35 minutos después de arrancar. No se iniciaron recursos nuevos al consultar.

Se descargaron y verificaron los hashes de los 24 modelos, los resúmenes contra los
CSV de episodios, las semillas de evaluación, los presupuestos, las terminaciones y
las observaciones constantes de los controles. `hidden` y `no_write` reproducen los
mismos resultados de tarea en todos los A3. Evidencia: `results/matched_memory/2026_12_04/integrity.json`.

## Rendimiento final

Media ± desvío muestral entre **tres semillas de entrenamiento**; 200 laberintos
por política. Los 200 laberintos se comparten entre semillas y condiciones: no se
tratan como 600 mapas independientes. Sin cámara, sin shaping, recompensa +1 al éxito,
horizonte de 300 acciones. Ver [protocolo](README.md) para diferencias entre entornos.

| Condición | Grilla: éxito | MiniWorld: éxito |
|---|---:|---:|
| Sin marcas | 22,8 ± 1,0% | 61,0 ± 1,7% |
| Escritura aprendida | 25,2 ± 2,5% | 62,8 ± 2,1% |
| Automática, lectura previa | 22,7 ± 2,6% | 63,7 ± 1,3% |
| Automática, lectura posterior | 23,0 ± 2,2% | 64,2 ± 2,0% |
| Política aleatoria (200 episodios, sin entrenar) | 24,5% | 50,0% |

![Éxito y variación entre semillas](../../results/matched_memory/2026_12_04/success.png)

La grilla queda prácticamente al nivel de la política aleatoria. La ganancia de
escritura aprendida frente a ausencia de marcas es de 2,3 puntos en promedio; por
semilla es 0,0 / 1,5 / 5,5 puntos. No se reproduce una ventaja del tamaño 67% contra
44%. Ese resultado del mail pertenece a una implementación/protocolo todavía no
auditado; este lote no permite descartarlo ni atribuirle la misma explicación.

En MiniWorld, las cuatro condiciones quedan entre 61,0% y 64,2%. La variante que
lee siempre un 1 obtiene una media ligeramente mayor que la lectura previa
informativa. Recuperar ese bit de novedad no produjo por sí mismo una mejora clara.
Son diferencias descriptivas: tres semillas no autorizan a afirmar equivalencia
exacta ni superioridad general.

## Ocultar las marcas: evidencia y control negativo

| Entorno y condición | Lectura normal | Lectura oculta | Cambio |
|---|---:|---:|---:|
| Grilla, aprendida | 25,2% | 24,0% | -1,2 pp |
| Grilla, automática previa | 22,7% | 20,7% | -2,0 pp |
| Grilla, automática posterior | 23,0% | 23,7% | +0,7 pp |
| MiniWorld, aprendida | 62,8% | 57,0% | -5,8 pp |
| MiniWorld, automática previa | 63,7% | 52,0% | -11,7 pp |
| MiniWorld, automática posterior | 64,2% | 44,5% | -19,7 pp |

**El control negativo de MiniWorld es el hallazgo más claro:** ocultar la marca
posterior cambia una entrada constante de 1 a 0 y reduce mucho el rendimiento,
aunque esa entrada nunca informó sobre visitas anteriores. Por eso una caída en
`hidden` no demuestra, por sí sola, uso de memoria espacial. Puede haber sensibilidad
a un cambio de distribución de entrada.

Para escritura aprendida en MiniWorld, el cambio al ocultar es 0,0 / -1,5 / -16,0
puntos por semilla; el promedio está muy influido por una corrida. En la grilla,
los cambios son -1,0 / +1,0 / -3,5 puntos. No aparece un efecto consistente grande.
Se conservan además pasos de todos los episodios y pasos sobre éxitos comunes en
`paired_contrasts.csv`, para no confundir eficiencia con completar casos más difíciles.

## Qué podemos responderle a Gaby

Este lote muestra que la dificultad de búsqueda difiere aun sin aprendizaje: la
política aleatoria resuelve 24,5% en la grilla y 50,0% en MiniWorld. Con ella, las
revisitas son 83,5% y 34,9% de las entradas respectivamente. Hay 1/200 éxitos en
hasta tres acciones en la grilla y 10/200 en MiniWorld.

Son indicios de diferencias de dinámica, topología y distribución de inicio/objetivo,
**no una identificación causal de cuál diferencia explica el resultado**. La grilla
es un árbol de pasajes entre 81 celdas, con movimientos cardinales y posición discreta;
MiniWorld tiene nueve habitaciones, giros/avances y posición continua más orientación.
Sus distancias iniciales se registran en grillas diferentes y no deben interpretarse
como un número común de acciones óptimas.

La hipótesis de que las marcas ayudan mucho en 2D pero no en MiniWorld **sigue sin
estar reproducida**. Sí identificamos un error de interpretación a evitar: confundir
sensibilidad a una entrada con aprovechamiento de memoria.

## Próximo paso recomendado

1. Recuperar el código, configuración y CSV del experimento original 67/44 y reproducirlo
   antes de gastar en más corridas del mismo protocolo. Comparar observación, acciones,
   generación de mapas, recompensa, lectura/escritura, horizonte y evaluación.
2. Revisar por qué PPO apenas supera al aleatorio en esta grilla. Una comparación
   acotada con accesibilidad local de las cuatro direcciones puede probar si la falta
   de información de paredes dificulta aprender navegación. Ese agregado debe darse
   por igual a las condiciones comparadas, con un control sin marcas.
3. Para aislar la diferencia con MiniWorld, variar una cosa dentro del mismo entorno:
   por ejemplo, posición continua frente a posición discretizada, conservando orientación,
   acciones, memoria y recompensa. Todavía no se ejecutó esta intervención.

No se lanzó entrenamiento adicional al terminar el análisis.

## Reproducción y archivos

Los modelos, checkpoints, logs y episodios están en
`runs/matched_memory/cloud_20261204` y en el bucket privado
`gs://rl-memoria-td-20261202-artifacts/matched-20261204/`.
Las tablas compactas, contrastes, auditoría y figura se versionan en
`results/matched_memory/2026_12_04/`. El analizador usa los CSV para verificar los
resúmenes; no calcula incertidumbre ignorando las semillas de entrenamiento.

```powershell
.venv/Scripts/python.exe -m experiments.matched_memory.analyze runs/matched_memory/cloud_20261204 --out results/matched_memory/2026_12_04
```
