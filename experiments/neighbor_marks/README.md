# ¿La memoria necesita informar qué salidas ya fueron visitadas?

El lote de acciones válidas eliminó choques, pero no produjo una ventaja clara
sobre el aleatorio ni un beneficio de la escritura aprendida. Este experimento
prueba una limitación más concreta: leer solo la marca actual no identifica cuál
de las salidas conduce a una celda visitada.

**Sobre el 67% contra 44%:** el usuario confirmó que Anita lo comunicó en un mail,
sin compartir implementación ni abrir un PR con esos resultados. Se conserva como
antecedente reportado, pendiente de reproducción. Este lote no intenta replicarlo
ni cuestiona su validez; evalúa una hipótesis en la grilla disponible de Fran.

## Contraste fijado antes de entrenar

9 modelos: tres contratos de lectura × semillas 0, 1 y 2. Un millón de pasos por
modelo (1.000.448 efectivos), cuatro entornos, misma configuración PPO, red,
recompensa +1 al éxito y 0 en otro caso, horizonte 300 y laberintos 9×9. Sin shaping.
Siempre se excluyen movimientos bloqueados con MaskablePPO.

| Lectura | Marca actual | Marcas de vecinos accesibles |
|---|---|---|
| none | 0 | 0, 0, 0, 0 |
| current | Antes de marcar la llegada | 0, 0, 0, 0 |
| neighbors | Antes de marcar la llegada | N, E, S, O |

Los dos agentes con memoria marcan automáticamente cada celda visitada. El vecino
se observa marcado si se visitó antes; una dirección sin pasaje devuelve 0 y su
canal de transitabilidad permite distinguirla de una salida no visitada. No se leen
marcas detrás de paredes, el objetivo ni el mapa global. La marca de la posición
inicial se escribe al reset, aunque el primer bit observado es 0 (primera visita).

Todos reciben **once valores**: posición (2), marca actual (1), direcciones
transitables (4), marcas vecinas (4). Los canales no disponibles se ponen en cero.
Esto conserva el tamaño de la red y obliga a reentrenar los controles, en vez de
comparar contra modelos anteriores con siete entradas. La acción sigue siendo
MultiDiscrete([4,2]); el bit de escritura no tiene efecto en ningún brazo porque
la memoria es automática. La máscara mantiene ambos valores del bit habilitados.

## Evaluación e intervenciones

Modelo final recargado; acciones estocásticas, sin seleccionar checkpoints.
200 episodios nuevos por evaluación: ambiente 14.000.000–14.000.199; acciones
15.000.000–15.000.199. Las mismas parejas de semillas en todos los casos.

- `normal` para todos.
- `hidden`: ocultar toda la información escrita para current y neighbors.
- `hide_neighbors`: ocultar solo los cuatro vecinos, conservando el bit actual,
  en el agente entrenado con neighbors.

Total: 18 evaluaciones y 3.600 episodios. Ocultar no borra el historial ni cambia
paredes, acciones, recompensas o transiciones. Una caída al ocultar puede incluir
efectos de distribución; interpretarla junto con los agentes entrenados sin esos
canales y la consistencia entre las tres semillas.

Dos controles adicionales, 200 episodios cada uno:

1. Aleatorio uniforme entre movimientos transitables.
2. Regla `unvisited_first`: elegir uniformemente una salida accesible cuya celda
   no esté marcada; si todas están marcadas, elegir entre todas las accesibles.

La regla usa exactamente los sensores locales disponibles para neighbors, sin
objetivo ni ruta óptima. **No es una política aprendida**. Si mejora claramente
pero PPO no, la información admite una estrategia útil y el próximo diagnóstico
debe mirar el aprendizaje. Si PPO mejora y empeora al ocultar vecinos, habrá
evidencia más específica del uso de esa lectura, limitada a este entorno/protocolo.

Se reportan media y desvío entre semillas, éxito, pasos de todos los episodios,
revisitas y cobertura. El campo `observed_one_rate` heredado mide solo el bit
actual, no la frecuencia de lectura de los vecinos.

## Relación con la materia

POMDP y elección de observación (`Clase 3`, p. 7), PPO (`Clase 10`, p. 19) y
dificultad de exploración con recompensa lejana (`Clase 12,13`, p. 2). Se modifica
la observación, no se atribuye el resultado a reward shaping. Los tests conservan
la verificación real de bootstrap de MaskablePPO ante truncamientos del lote anterior.
La máscara usa la [implementación oficial de SB3-Contrib](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html).

## Ejecución y presupuesto

```powershell
.venv/Scripts/python.exe -m experiments.neighbor_marks.suite --out runs/neighbor_marks/batch --workers 4
```

La suite rechaza directorios existentes, hace dos smoke tests y no lanza la matriz
si la estimación preventiva supera 45 minutos. VM CPU existente, cuatro procesos
máximo. Timeout interno 45 minutos y apagado externo **a la hora de arrancar**, sin
reinicio automático. Respaldos periódicos, checkpoints y copia final antes de apagarse.

Prefijo independiente: `gs://rl-memoria-td-20261202-artifacts/neighbors-20261205/`.
No requiere chat ni PC abierta. Se ejecuta `analyze.py` automáticamente al completar
la matriz: verifica hashes, presupuestos, medias contra CSV, semillas comunes y
cero choques, y escribe tablas en `runs/batch/analysis/`.

```powershell
gcloud storage rsync -r gs://rl-memoria-td-20261202-artifacts/neighbors-20261205 runs/neighbor_marks/cloud_20261205
.venv/Scripts/python.exe -m experiments.neighbor_marks.analyze runs/neighbor_marks/cloud_20261205/runs/batch --out results/neighbor_marks/2026_12_05
```

Finalización correcta requiere `exit.json` con exit_code 0, status complete con
nueve trabajos correctos y `analysis/integrity.json`. Un timeout o error de análisis
se informa como problema técnico, no como resultado negativo de aprendizaje.

## Lanzamiento verificado (5/12/2026)

Código congelado: `3d07a37a0448478c77d3aa49ef3095b28c99793d`.
Inicio de VM: 13:45:57 de Argentina; corte externo: 14:45:57.
Pasaron **60 tests en Linux** en 30,49 segundos y los dos smoke tests de 16.384
pasos. Estimación preventiva de la suite: 1.543 segundos (26 minutos), por debajo
de su límite. Se verificaron cuatro entrenamientos simultáneos con 49.152 pasos
cada uno. Esto confirma el arranque; consultar el estado y el análisis del bucket
para conocer la finalización y los resultados, todavía pendientes al registrar esto.
