# Memoria externa sin cámara

Este experimento usa una grilla nueva de 9×9 y el MiniWorld disponible en el
repositorio. Las implementaciones que originaron los valores de 67/44 % y
~85 % del mail siguen pendientes de auditoría. Sus resultados corresponden a
otro protocolo.

## Qué ve el agente

En la grilla se observan fila, columna y la marca de la celda actual. El agente
solo conoce las paredes al intentar moverse. La prueba de la grilla recorre una
celda, la marca al salir y vuelve a entrar. La marca observada pasa de 0 a 1.
Con las marcas ocultas, las coordenadas son las mismas y el bit sigue en 0.

En MiniWorld se observa posición, orientación y la marca actual. El marcado
automático escribe al llegar. Si se lee después de escribir, la marca actual
siempre vale 1. Leer antes de escribir permite distinguir estos casos:

| Celda | Visita | Lectura después | Lectura antes |
|---|---|---:|---:|
| (4, 1) | Inicio | 1 | 0 |
| (5, 2) | Primera visita | 1 | 0 |
| (4, 1) | Revisita | 1 | 1 |

En un POMDP, dos historias pueden producir la misma observación. El bit previo
a la escritura distingue si la celda ya había sido marcada. PPO aprende a
elegir acciones a partir de esa observación y de la recompensa por llegar al
objetivo. Que el bit tenga información es una cuestión distinta de cuánto la
aprovecha la política.

## Protocolo

Se reutilizaron los hiperparámetros de PPO del proyecto, con una política MLP,
cuatro entornos en paralelo y semillas de entrenamiento 0, 1 y 2. Se usaron
100 laberintos de evaluación por política, con las semillas 10000 a 10099 en
todas las condiciones. El horizonte fue de 300 pasos, sin shaping. La media de
pasos incluye los episodios truncados y la tasa de revisita se calcula sobre
entradas a celdas, excluyendo movimientos bloqueados y pasos sin cambio de celda.

La grilla usa laberintos conexos generados con búsqueda en profundidad y elige
inicio y objetivo al azar. Ambas políticas tienen el mismo espacio de
observaciones y acciones. En la condición sin memoria, el bit observado
permanece en cero y se ignora la orden de escribir. La evaluación con marcas
ocultas reutiliza la política entrenada para marcar y cambia únicamente lo
que ve. Esa intervención mide la sensibilidad a la entrada durante el test.

```bash
python -m pytest -q tests/test_grid_memory.py
python -m experiments.compare_memory --env grid --steps 262144
python -m experiments.miniworld_memory
python -m experiments.compare_memory --env miniworld --steps 65536
```

En esta máquina, MiniWorld se ejecutó sin inicializar OpenGL. Se sustituyeron
temporalmente los recursos de dibujo y el render durante la prueba local.
La generación del laberinto, la física, las colisiones y las observaciones
vectoriales usaron el código del entorno. Los dos comandos de MiniWorld
usan su inicialización estándar cuando hay un contexto OpenGL disponible.

## Resultados

Hay tres entrenamientos por condición. Cada columna de semilla muestra el
porcentaje de éxito en 100 laberintos. Los pasos y las revisitas se promedian
sobre los 300 episodios de cada fila.

| Entorno y condición | Semilla 0 | Semilla 1 | Semilla 2 | Éxito medio | Pasos | Revisitas |
|---|---:|---:|---:|---:|---:|---:|
| Grilla, sin marcas | 18 % | 14 % | 17 % | 16,3 % | 268,2 | 83,9 % |
| Grilla, escritura aprendida | 21 % | 16 % | 22 % | 19,7 % | 260,6 | 82,5 % |
| Grilla, escritura aprendida con lectura oculta en test | 15 % | 19 % | 21 % | 18,3 % | 263,5 | 83,0 % |
| MiniWorld, lectura después de escribir | 55 % | 57 % | 50 % | 54,0 % | 191,1 | 30,0 % |
| MiniWorld, lectura antes de escribir | 44 % | 48 % | 52 % | 48,0 % | 200,8 | 34,1 % |

En la grilla, con 262.144 pasos de entrenamiento por modelo, el agente que
aprende a marcar resolvió más laberintos que el agente sin memoria en las
tres semillas. La ventaja media fue de 3,3 puntos porcentuales. Al ocultar
la lectura, el éxito cayó en dos semillas y subió en una. La ablación deja
abierta la pregunta de cuánto de la ventaja se debe a la lectura de marcas.

En MiniWorld, con 65.536 pasos de entrenamiento por modelo, recuperar la
información de la marca previa dio menos éxito medio y más revisitas. La
traza explica por qué el bit leído después de escribir carece de información
sobre visitas anteriores. La comparación de PPO deja abierta la posibilidad
de que un entrenamiento más largo, una observación distinta o el protocolo
original cambien el resultado. Los dos presupuestos se usan para comparaciones
dentro de cada entorno.

Los episodios y modelos quedaron en `runs/grid_memory/` y
`runs/miniworld_memory/`. Se verificaron 1.500 episodios y tres semillas
completas por condición. Pasaron los dos tests de la grilla y los 13 tests
del repositorio con el render sustituido para MiniWorld.
