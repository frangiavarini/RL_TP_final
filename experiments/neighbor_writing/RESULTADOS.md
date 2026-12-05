# Escritura aprendida útil, pero inferior al marcado automático

El último lote terminó completo: nueve modelos, 9.004.032 transiciones, 24
evaluaciones y 4.800 episodios, más 400 de controles. Exit_code 0; VM apagada el
5/12/2026 a las 16:20:19 (UTC−3), tras unos 22 minutos. Pasaron 66 tests Linux
antes de entrenar. Código congelado: `65170a3`.

La auditoría local coincide con la automática de la VM: hashes, configuración,
semillas, medias contra CSV, presupuestos, finales de episodio y cero choques.
Los resultados compactos están en `results/neighbor_writing/2026_12_05/`;
artefactos crudos en `gs://rl-memoria-td-20261202-artifacts/writing-20261205/`.

## Tarea y reconocimiento del objetivo

El entorno elige inicio y objetivo distintos al reset. La política observa posición,
pasajes y marcas, pero **no la posición, distancia ni dirección del objetivo**.
Después de moverse, el entorno verifica `self.cell == self.goal`. Si coincide,
devuelve +1 y `terminated=True`; en otro caso, recompensa 0. Llegar a 300 acciones
sin éxito produce `truncated=True`. No existe acción de declarar llegada ni se
requiere reconocer visualmente el objetivo. PPO usa las recompensas para aprender
a buscar eficientemente un objetivo oculto. Los datos privilegiados calculados
para métricas, como distancia inicial, no entran a la red.

## Comparación final

Todos usan lectura de vecinos accesibles, once entradas, movimientos válidos,
PPO/configuración común, 1M de entrenamiento y el mismo orden escribir–mover–leer.
En none los canales de marcas son cero. No se usa shaping ni costo por escribir.

| Agente | Éxito | Semillas 0 / 1 / 2 |
|---|---:|---|
| Sin marcas | 34,17 ± 2,25% | 32,0 / 34,0 / 36,5% |
| Escritura aprendida | **42,50 ± 5,77%** | **49,0 / 38,0 / 40,5%** |
| Marcado automático | **54,67 ± 3,82%** | **50,5 / 58,0 / 55,5%** |
| Aleatorio entre acciones válidas | 37,50% | No entrenado |
| Regla de preferir vecinos no visitados | 66,00% | No entrenada |

Media ± desvío muestral entre tres semillas entrenadas, 200 episodios por modelo.
Los controles programados tienen una sola secuencia de acciones sobre esos mismos
200 laberintos. El test es nuevo (ambiente 16.000.000, acciones 17.000.000, más índice
de episodio); sus porcentajes no se mezclan con el test anterior de lectura vecina.

Learned supera none en +17 / +4 / +4 puntos: dirección consistente, magnitud
desigual y media influida por la semilla 0. Queda debajo de automatic en -1,5 /
-20 / -15 puntos. No se afirma significancia estadística de diferencias pequeñas
contra el control aleatorio. El marcado automático conserva la ventaja grande.

## ¿Depende de lo que escribe?

| Intervención al evaluar | Automatic | Learned |
|---|---:|---:|
| Normal | 54,67% | 42,50% |
| Ocultar todas las marcas | 25,17% | 27,17% |
| Ocultar solo los vecinos | 24,50% | 28,17% |
| Prohibir escritura | No evaluado | 27,17% |

En learned, ocultar o prohibir escribir reduce éxito en las tres semillas (-17,5 /
-8 / -20,5 puntos); hidden y no_write coinciden episodio por episodio en la tarea.
Ocultar solo vecinos también perjudica a las tres (-14,5 / -10,5 / -18 puntos).
Junto con la ventaja sobre none, esto respalda que la política aprendida aprovecha
la memoria que escribe. Una intervención de ocultar también cambia la distribución
de observaciones; no se identifica toda la caída con un efecto puro de memoria.

## Escritura y exploración

Learned ejecuta escrituras en 28,9% de los pasos, calculado como promedio del
porcentaje por episodio y luego por semilla. Por semilla: 46,5 / 17,5 / 22,7%.
No aprendió simplemente a escribir siempre, pero eso no demuestra que elija
estratégicamente las marcas: no se inspeccionaron mapas finales ni contextos de
escritura de este lote. Puede remarcar lugares ya escritos. No hay premio por
escribir menos, por lo que no se presenta esa reducción como mayor eficiencia.

| Agente | Pasos medios, incluidos fallos | Revisitas | Celdas visitadas |
|---|---:|---:|---:|
| None | 231,1 | 84,1% | 21,7 |
| Learned | 211,6 | 79,1% | 27,0 |
| Automatic | 168,9 | 54,8% | 32,1 |

## Cierre

La evidencia permite separar dos conclusiones: una lectura local útil vuelve
beneficiosa la memoria externa automática, y aprender a escribir con esa lectura
también mejora frente a no disponer de marcas, aunque es menos eficaz y más variable.
La regla programada sigue siendo una referencia superior en este test.

Esto cierra la exploración prevista para la entrega. No se entrenaron nuevas
arquitecturas ni se buscó otra configuración para hacer ganar a learned. Tampoco
demuestra semántica sofisticada de marcas, transferencia de tamaño ni una causa
única de la diferencia con MiniWorld. El 67%/44% comunicado por Anita sigue siendo
un antecedente sin código compartido, no una réplica de estos experimentos.

```powershell
.venv/Scripts/python.exe -m experiments.neighbor_writing.analyze runs/neighbor_writing/cloud_20261205/runs/batch --out results/neighbor_writing/2026_12_05
```
