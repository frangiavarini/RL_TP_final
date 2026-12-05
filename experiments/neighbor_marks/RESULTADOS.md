# Leer las marcas vecinas permite a PPO aprovechar la memoria automática

Los nueve modelos terminaron correctamente el 5/12/2026: 9.004.032 transiciones,
18 evaluaciones y 3.600 episodios, más 400 de controles. Los 60 tests pasaron antes
de entrenar. La VM se apagó a las 14:06:15 de Argentina (unos 20 minutos desde
el arranque), con exit_code 0. Código congelado: `3d07a37`.

La auditoría local coincide con la realizada automáticamente en la VM: hashes de
modelos, presupuestos, configuración común, medias contra CSV, semillas/distancias
iniciales compartidas, finales de episodio y cero colisiones. Artefactos compactos:
`results/neighbor_marks/2026_12_05/`; modelos y episodios crudos en el bucket
`gs://rl-memoria-td-20261202-artifacts/neighbors-20261205/`.

## Resultado principal

| Agente | Éxito | Semillas de entrenamiento 0 / 1 / 2 |
|---|---:|---|
| PPO sin marcas | 30,67 ± 0,58% | 31,0 / 31,0 / 30,0% |
| PPO con marca actual | 28,33 ± 1,26% | 27,0 / 29,5 / 28,5% |
| PPO con marca actual y vecinas | **56,67 ± 1,76%** | **55,0 / 58,5 / 56,5%** |
| Aleatorio entre movimientos válidos | 31,50% | No entrenado |
| Regla de preferir vecinos no visitados | 61,50% | No entrenada |

Media ± desvío muestral entre tres semillas de entrenamiento. Cada evaluación usa
200 episodios nuevos; cada control no entrenado usa una sola secuencia de acciones
sobre esos mismos episodios. No se reporta una dispersión equivalente para esos
controles ni significancia estadística de diferencias pequeñas contra ellos.

La lectura vecina mejora sobre ninguna memoria en **+24,0 / +27,5 / +26,5 puntos**
y sobre la lectura actual en **+28,0 / +29,0 / +28,0 puntos**. La diferencia es
consistente en las tres semillas. Todos tienen once entradas, la misma red, PPO,
presupuesto, recompensa sin shaping, paredes locales y movimientos inválidos
excluidos. Los dos brazos con memoria escriben automáticamente cada visita; la
intervención principal es qué se puede leer.

## Intervención sobre el mecanismo

| Política evaluada | Lectura normal | Ocultar toda marca | Ocultar solo vecinas |
|---|---:|---:|---:|
| Entrenada con marca actual | 28,33% | 28,67% | No aplica |
| Entrenada con marcas vecinas | **56,67%** | **18,67%** | **20,00%** |

Se conserva el mismo modelo, laberintos, máscaras de acciones e historial escrito.
Solo se ocultan canales de observación. Ocultar vecinos empeora -36,5 / -33,0 /
-40,5 puntos según semilla. Esto, junto con la comparación entre agentes entrenados
con diferentes lecturas, aporta evidencia de uso de la información vecina.
La caída no mide exclusivamente el valor de la memoria: poner todos esos bits en
cero también cambia la distribución de observaciones y puede representar falsamente
salidas ya visitadas como nuevas. No se interpreta el rendimiento por debajo de
none como una estimación adicional del beneficio de memoria.

## Exploración

| PPO | Pasos medios (todos los episodios) | Revisitas | Celdas visitadas |
|---|---:|---:|---:|
| Sin marcas | 234,6 | 82,7% | 21,0 |
| Marca actual | 238,6 | 83,0% | 21,1 |
| Marcas vecinas | **167,7** | **54,3%** | **34,6** |

La regla programada logra 163,4 pasos, 55,2% de revisitas y 36,1 celdas visitadas.
PPO se aproxima a ese comportamiento en las métricas, pero esto no demuestra que
haya aprendido exactamente la misma regla. El éxito medio de PPO aún está por
debajo del 61,5% del control programado en esta evaluación.

## Conclusión para el TP y límites

En esta grilla, con acciones válidas y marcado automático, **la forma de leer la
memoria es decisiva**: indicar si la celda actual fue visitada no aporta una ventaja,
mientras que identificar vecinos accesibles ya visitados mejora claramente éxito
y exploración. Es un resultado positivo de memoria externa con PPO, con controles
de arquitectura, entrenamiento e intervención sobre la lectura.

Todavía no es un resultado de escritura aprendida: el agente no decide qué marcar.
Tampoco reproduce el 67%/44% comunicado por Anita sin código ni prueba por sí solo
la causa de la diferencia con MiniWorld. La lectura espacial constituye una
explicación candidata que debe contrastarse allí con sensores y controles análogos.
El test tiene 200 laberintos y tres semillas; no se generaliza a tamaños mayores.

El siguiente contraste natural es escritura aprendida frente a automática usando
esta misma lectura, igualando explícitamente el momento de escritura/lectura. Otra
extensión separada es transferir la lectura local a MiniWorld. No se inició ninguna
de estas corridas al cerrar este análisis.

## Reproducir la auditoría

```powershell
.venv/Scripts/python.exe -m experiments.neighbor_marks.analyze runs/neighbor_marks/cloud_20261205/runs/batch --out results/neighbor_marks/2026_12_05
```
