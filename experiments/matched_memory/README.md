# Lectura y escritura de memoria en dos entornos

Lote autónomo del 04/12/2026, rama `codex/comparacion-entornos`.
**Finalizado y auditado:** ver [RESULTADOS.md](RESULTADOS.md). Las 24 corridas y las
48 evaluaciones terminaron correctamente; la VM se apagó el 04/12 a las 19:59 de Argentina.
Se apoya en el PR #22 de Fran (`9764d31`) y en el diagnóstico previo integrado en main.
No modifica sus archivos: extiende `GridMemory` y envuelve el `MarkedMaze` original.

**Despliegue confirmado:** código congelado `67d8e3a`, VM iniciada el 04/12 a las
19:24:41 de Argentina, límite externo de cuatro horas (aproximadamente 23:25).
Pasaron **37 tests en Linux en 28,15 s**. Ambas pruebas cortas terminaron; el estimador
conservador calculó 4.895 segundos para el lote y permitió continuarlo. Se observaron
los primeros cuatro entrenamientos de grilla avanzando por encima de 250k pasos.
Ese fue el control de arranque. La finalización se verificó posteriormente con
`status.json`, `exit.json` y la auditoría de los artefactos descargados; ver RESULTADOS.

## Pregunta y plan cerrado

¿La diferencia entre grilla y MiniWorld se relaciona con la información disponible
en las marcas, con aprender a escribirlas o con la dificultad de navegación?

24 entrenamientos: dos entornos × cuatro condiciones × tres semillas (0, 1, 2).
1.000.000 de transiciones solicitadas por modelo, redondeadas al rollout de PPO.
Primero se completa la grilla; luego MiniWorld. No hay búsqueda de hiperparámetros.

| Condición | Escritura | Lectura de la marca actual |
|---|---|---|
| `none` | Ignorada | Siempre 0 |
| `learned` | El agente marca la celda de salida antes de moverse | Marca de la celda de llegada |
| `auto_before` | El ambiente marca al llegar | Valor anterior a esa actualización |
| `auto_after` | El ambiente marca al llegar | Siempre 1 |

En `auto_before` el valor previo se entrega en la observación de esa transición:
no se conserva artificialmente durante toda la permanencia en la celda. En el reset
vale 0; después de una acción inmóvil puede valer 1. Es la semántica del control de Fran.
Un bit 0 en la acción no borra marcas.

Protocolo común: PPO MlpPolicy con los hiperparámetros de `configs/base.yaml`, cuatro
entornos por modelo, CPU, un thread de PyTorch, horizonte de 300 acciones y recompensa
**+1 al éxito, 0 en otro caso, sin shaping**. Se normalizan coordenadas a [-1, 1].
MiniWorld también recibe seno/coseno de orientación porque gira y avanza; la grilla
usa cuatro movimientos cardinales. Solo se lee la marca actual, sin vecinos ni paredes.
Esto homologa las condiciones de memoria y el criterio de recompensa, pero NO hace
idénticas las topologías, la dinámica, la dimensión de observación o el costo de moverse.
No mezclar estas corridas con las de Fran como si el protocolo fuera el mismo.

## Evaluación y mecanismos

200 laberintos por modelo/intervención: semillas 8.000.000–8.000.199, RNG de acciones
9.000.000–9.000.199, distintos de los tests anteriores. Acciones muestreadas.
Se evalúa el modelo recargado desde disco. Cada semilla entrenada conserva su fila.

- `normal` para todas las condiciones.
- `hidden` para learned/auto_before/auto_after, conservando escritura real.
- `no_write` para learned, bloqueando la escritura desde el inicio.

Total: 48 evaluaciones de políticas entrenadas, **9.600 episodios**. Además, dos
baselines aleatorios de 200 episodios y pruebas cortas separadas, que no se mezclan
con los resultados principales.

CSV por episodio: éxito, pasos (incluidos fallos), revisitas por entrada, celdas
visitadas, entradas, distancia inicial, bloqueos, giros, tasa de escritura y frecuencia
del bit observado. La distancia inicial usa pasajes de grilla en 2D y la grilla auxiliar
de MiniWorld en 3D: no es una medida común de acciones óptimas. La fracción de bloqueos
en MiniWorld solo cuenta avances sin desplazamiento; los giros se registran aparte.

Interpretación prevista:

1. Si auto_before supera a none y learned no lo hace, aprender escritura es un candidato
   a cuello de botella. Hace falta además comprobar la sensibilidad a la lectura.
2. Si hidden perjudica auto_after, la caída se produce al cambiar una constante y no
   prueba memoria histórica. Es el control negativo explícito.
3. Si el efecto difiere entre entornos, analizar cobertura, bloqueos, giros, distancias
   y presupuestos antes de atribuirlo a «2D contra 3D». Un experimento posterior puede
   igualar geometría o acciones; este lote no identifica todas las causas a la vez.
4. No se elige el mejor checkpoint mirando este test. Se informa el final de 1M.

## Validación y velocidad

MiniWorld conserva construcción, geometría, física, colisiones y contexto OpenGL.
Se omite solo dibujar la imagen que el actor no recibe. Un test compara la versión
rápida con el render real en las cuatro condiciones, dos semillas y secuencias de
acciones: observaciones, posiciones, marcas, recompensas y terminaciones deben coincidir.
Los diez tests nuevos pasaron localmente (incluidos los cuatro de equivalencia).
El arranque cloud ejecuta todos los tests con Xvfb antes de permitir el lote.

Dos smoke tests de 16.384 pasos verifican entrenamiento/guardado/carga/evaluación y
estiman rendimiento. Si fallan o la estimación conservadora excede 3h30, no se inicia
la matriz completa: se registra el motivo y se apaga la VM. La matriz no reduce
silenciosamente su presupuesto ni reanuda carpetas parciales.

## Operación autónoma y gasto

Se reutiliza `rl-memory-pilot`, `us-central1-a`, proyecto `rl-memoria-td-20261202`.
El proyecto global de gcloud no se cambia. No se crea GPU ni se tocan recursos del grupo.
El startup corre como servicio de la VM: no depende del chat, de SSH ni de esta PC.

- Máximo externo de VM: **4 horas**, acción STOP, sin reinicio automático.
- Timeout interno de la suite: **3h30**, con margen para tests y respaldo.
- Un snapshot estable se sube aproximadamente cada 90 segundos más el tiempo de copia.
- Se guardan checkpoints cada 250k pasos y el modelo final mediante reemplazo atómico.
- Al terminar o fallar, se respalda el estado y se solicita apagado.
- Ninguna salida original del piloto, seguimiento previo o PR de Fran se sobrescribe.

La tarifa de referencia de c2d-highcpu-16 es ~USD 0,60/h: el techo de cómputo de este
arranque es ~USD 2,40; almacenamiento y transferencias son adicionales. No es una
lectura del saldo ni de la factura. El disco y el bucket persisten al apagar la VM.

Artefactos:

`gs://rl-memoria-td-20261202-artifacts/matched-20261204/`

Ahí quedan `tests.log`, `environment.txt`, `startup.log`, `exit.json` y
`runs/batch/{plan,estimate,status,summary}.json`, CSV, manifiestos, modelos y checkpoints.
`status.json` debe indicar `state: complete`, 24 resultados con `ok: true`; el proceso
debe dejar `exit.json` con `exit_code: 0`. Un timeout o falla se informa como tal,
no como un lote completo. Conservar los artefactos y no reiniciar la VM para consultarlos.

```powershell
# Estado (sin arrancar la VM):
gcloud compute instances describe rl-memory-pilot --project=rl-memoria-td-20261202 --zone=us-central1-a --format="value(status)"
gcloud storage cat gs://rl-memoria-td-20261202-artifacts/matched-20261204/runs/batch/status.json
# Descarga tras terminar:
gcloud storage rsync -r gs://rl-memoria-td-20261202-artifacts/matched-20261204 runs/matched_memory/cloud_20261204
```

Reproducción local del plan (no entrena sin --execute):

```bash
python -m experiments.matched_memory.suite --out runs/matched_memory/plan_nuevo
# Linux con pantalla virtual:
xvfb-run -a python -m experiments.matched_memory.suite --out runs/matched_memory/lote_nuevo --execute --workers 4
```
