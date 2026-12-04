# Diagnóstico de memoria externa

Trabajo aislado en `codex/diagnostico-memoria`, iniciado el 02/12/2026.
Para la interpretación y prioridades, leer [RESULTADOS.md](RESULTADOS.md).
Agrega archivos en este directorio, tests, una fixture de limpieza y resultados propios.
No modifica `marcas/`, `train.py`, `evaluate.py`, configuraciones ni scripts de GCP del grupo.
Esto reduce conflictos de merge con cambios todavía locales de Anita.

## Preguntas y decisiones previas a las corridas

1. ¿A3 no necesita memoria en 3x3, o no consigue aprender una escritura útil?
2. ¿Aumentar exclusivamente la entropía del bit mejora la tarea y la dependencia de las marcas?
3. ¿La cámara y los sensores de paredes hacen innecesaria la memoria externa?
4. ¿El shaping ayuda a aprender antes, o perjudica el resultado con presupuesto fijo?
5. ¿Se mantiene correctamente el bootstrap al agotar el tiempo?

No se premia escribir: una mayor tasa de escritura no es una mejora por sí sola.
La intervención de entropía se acepta como prometedora solo si mejora éxito/eficiencia
y produce una dependencia interpretable de la información escrita. Si solo aumenta
la escritura, es un resultado negativo. No se promete que A3 deba superar A2:
la marca automática ya proporciona un historial de visitas completo con un bit.

## Auditoría de terminated y truncated

El ambiente existente conserva ambas señales. SB3 2.9.2 traduce a `done` en su
interfaz vectorizada, pero conserva `TimeLimit.truncated = truncated and not terminated`
y `terminal_observation`. Tanto PPO como RecurrentPPO agregan `gamma * V(terminal_observation)`
a la recompensa del rollout cuando hay timeout. Así no pierden el bootstrap.

Los tests ejecutan ambos algoritmos en un ambiente de un paso con recompensa 1,
gamma 0.9, valor final 7 y observación de reset con valor -3. Comprueban que:

- timeout: la recompensa almacenada es 7.3;
- éxito terminal: es 1;
- terminal y timeout simultáneos: es 1 (precedencia de terminación real).

También se verifica el potencial no nulo al truncar en MiniWorld.
Al construir esta prueba apareció un detalle: el reset con semilla 42 puede dejar
al agente ya cerca del objetivo. El test lo coloca lejos para aislar el timeout.
El ambiente original no garantiza que el objetivo esté oculto o lejos al inicio;
es una limitación de la tarea que conviene cuantificar, no evidencia de un bug de bootstrap.

Esto cubre la interpretación de límite de tiempo externo usada por el repo.
Si se define otra tarea cuyo horizonte finito sea parte del objetivo, debe revisarse
el estado temporal y su semántica de terminación, no cambiar done arbitrariamente.

En Windows/Python 3.13, los tests nuevos pasan de forma aislada, pero la batería
completa presentó errores nativos de Pyglet/OpenGL, incluso después de agregar
limpieza explícita para los entornos de los tests históricos. No se presenta esa
limpieza como solución comprobada del fallo nativo. La validación conjunta se
ejecuta también en Linux/Python 3.11 antes de permitir cualquier entrenamiento cloud.
Un smoke test con SubprocVecEnv en Windows quedó bloqueado y fue detenido; con
un solo entorno pasaron entrenamiento, guardado y evaluación de PPO y RecurrentPPO.
Al repetir fuera del sandbox, el smoke test de RecurrentPPO con dos subprocesos
completó correctamente. El evaluador LSTM generó CSV idénticos al repetir las semillas.

## Análisis que ya se puede reproducir

Desde la raíz del repo:

```bash
python -m experiments.memory_diagnostics.analyze results/runs --out results/memory_diagnostics/replica_2026_11_26
python -m experiments.memory_diagnostics.plot results/memory_diagnostics/replica_2026_11_26/analysis.json --out results/memory_diagnostics/replica_2026_11_26/diagnostico.png
python -m pytest -q tests
```

La réplica tiene tres semillas por agente. Sus resultados no se mezclan con la tanda
del 28/11 ni con el experimento 2D no publicado. Hay comparación pareada por semilla
del laberinto, pero el evaluador histórico no fijaba el RNG de acciones.

Se distinguen pasos de todos los episodios (incluidos fallos al límite), pasos de
éxitos y pasos en el subconjunto de laberintos exitosos en ambas condiciones.
Las tasas de escritura se informan tanto agrupando pasos como promediando episodios,
sin tratar los pasos correlacionados como muestras independientes.
`first_visit` incluye pasos inmóviles durante la primera visita a esa celda.
`n_open` NO identifica necesariamente bifurcaciones del laberinto: cuenta celdas vecinas.

Hallazgos de la réplica:

- A3 escribe en promedio 0.36%, 41.49% y 8.58% de los pasos por episodio según la semilla,
  con éxitos de 94%, 95% y 96%. La frecuencia sola no explica el éxito.
- Ocultar marcas a A2 reduce el éxito 2, 4 y 6 puntos porcentuales; aumenta los pasos
  sobre todos los episodios 9.63, 14.73 y 19.28.
- En A3, ocultarlas aumenta el éxito 1, 4 y 1 puntos, pero entre los laberintos exitosos
  en ambas condiciones suma 5.14, 4.93 y 11.18 pasos. No afirmar que jamás usa marcas.
- En las semillas 1 y 2 hay más escritura en celdas ya marcadas que en no marcadas.
  Con un bit persistente, esas reescrituras no agregan información.

`write_rate` cuenta acciones de escritura de A3, no las marcas automáticas de A2.
Por eso A2 tiene `write_rate=0` aunque marque todas las celdas visitadas. El resumen
nuevo agrega la fracción de celdas visitadas que quedaron marcadas, comparable entre agentes.

## Sensores: contratos explícitos

| Nombre | Observación | Uso |
|---|---|---|
| camera | Cámara y vector original de marcas/accesibilidad | Compatible con modelos históricos |
| pose_marks | Posición continua normalizada, seno/coseno de orientación, marca de celda actual | Nuevo entrenamiento, sin cámara ni sensores de paredes |
| local_marks | Misma propiocepción + marcas vecinas y accesibilidad | Nuevo entrenamiento, distingue visión de información local |

Estas variantes NO reproducen aún el código de Anita. Incluyen orientación explícita
porque MiniWorld tiene giros y movimiento relativo. La grilla 2D podría tener otro
contrato. La comparación entre sensores cambia entradas y encoder, por lo que no es
una ablación pura de memoria. La comparación A0/A1/A2/A3 dentro de cada contrato sí
mantiene sensores, presupuesto y recompensa. No hay posición del objetivo en la observación.

Atención: A2 con `pose_marks` siempre observa 1 en la celda actual, porque se marca
antes de observar. Es una condición degenerada sin lectura informativa del historial,
no una memoria externa funcional. A2 necesita vecinos o una semántica distinta de
lectura/actualización para distinguir una primera visita de una revisita.

## Evaluaciones de mecanismo y generalización

El evaluador nuevo admite modelos históricos y nuevos. Fija semillas de ambiente y
de muestreo de acciones por episodio, registra hash del modelo y del código, y nunca
sobrescribe una carpeta existente. Reinicia la memoria LSTM en cada episodio.

- `normal`: sin intervención.
- `hidden`: oculta marcas en imagen y vector, conserva la escritura.
- `random`: observaciones de marcas aleatorias (también es cambio de distribución).
- `no_write`: bloquea escrituras de A3 desde el inicio. En CSV, `value` es la propuesta
  de la política y `wrote` indica si realmente se escribió.
- `current_only`: control adicional de A2, diseñado después de iniciar el piloto.
  Conserva visible la marca de la celda actual y oculta las demás, tanto en imagen
  como en vector. A2 siempre observa 1 en su celda actual durante entrenamiento;
  `hidden` cambia también esa constante a 0. Comparar `normal`, `hidden` y este
  control ayuda a distinguir dependencia de historia espacial de ese cambio de
  distribución. No se agrega retroactivamente al plan original ni se mezcla con él.

Se evalúa 3x3 y 4x4 con el mismo límite de 300 pasos, sin reentrenar ni cambiar sensores.
Si todos fallan en 4x4, no distingue falta de memoria de dificultad de transferencia.
Un experimento posterior con mayor horizonte debe ser una comparación adicional,
no reemplazar silenciosamente el presupuesto de 4x4.
El mapa muestra marcas reales; en hidden/random no representa necesariamente lo observado.

```bash
python -m experiments.memory_diagnostics.evaluate runs/ALGUNA_CORRIDA --out runs/memory_diagnostics/eval_unica --size 4 --episodes 100 --intervention normal
python -m experiments.memory_diagnostics.suite generalization --models runs/HISTORICOS --out runs/memory_diagnostics/generalization
```

El segundo comando genera un plan y enumera modelos faltantes. Agregar `--execute`
solo cuando estén disponibles. Acceso pendiente al bucket histórico `gs://migas-de-pan-runs`.

## Piloto y confirmación

```bash
python -m experiments.memory_diagnostics.suite pilot --out runs/memory_diagnostics/pilot
python -m experiments.memory_diagnostics.suite pilot --out runs/memory_diagnostics/pilot --execute --workers 2
```

Piloto: 15 entrenamientos, una semilla, 100k pasos solicitados cada uno, cuatro entornos.
SB3 redondea al rollout completo (100352 pasos reales por corrida).

- Cámara: A0/A2/A3 x goal/none (6).
- Cámara A3 goal con peso de entropía del bit 3, contra el control de peso 1 (1).
- Sin cámara: pose_marks/local_marks x A0/A1/A2/A3, sin shaping (8).

Cada modelo se evalúa en 50 laberintos por tamaño/intervención. El piloto sirve para
estimar throughput, detectar errores y elegir una hipótesis; NO para afirmar superioridad
robusta. El modo `confirmation` genera la misma matriz con 2M pasos y tres semillas
(45 entrenamientos, 90M pasos). No se lanza automáticamente: elegir después del piloto
solo la comparación que discrimine las hipótesis, con controles completos.
El conjunto de confirmación usa semillas de ambiente distintas del piloto/histórico.

El piloto completó las 15 corridas y 76 evaluaciones (3.800 episodios); los modelos
y datos crudos se descargaron a `runs/memory_diagnostics/pilot_cloud`. Ver tablas y
figura en `results/memory_diagnostics/pilot_2026_12_03`. Son 100k pasos y una semilla,
no una réplica de los entrenamientos largos originales.

Seguimiento acotado, definido después del piloto: `suite bit_entropy` genera SOLO
dos corridas A3/cámara/goal con pesos de entropía 1 y 3, semilla 0 y 2M pasos cada
una. No es confirmación entre semillas. Evalúa 100 episodios nuevos por condición.
El piloto favoreció al peso 1; este seguimiento pregunta si el resultado persiste
con más entrenamiento, sin elegir retrospectivamente el mejor presupuesto.
`cloud_followup.sh` ejecuta primero ocho controles `current_only` sobre los cuatro
modelos A2 del piloto y luego esas dos corridas. Usa una copia nueva del código,
conserva los resultados del piloto, reutiliza sus dependencias, limita el entrenamiento
a 5.400 segundos y apaga la VM al salir. Mantener además el límite externo de dos horas.

No se reanudan entrenamientos incompletos automáticamente. El runner saltea comandos
terminados con la misma especificación; una carpeta de entrenamiento parcial requiere
un nuevo destino o una decisión explícita. No se reinterpretan checkpoints con otra config.

## Cloud y reproducibilidad

Proyecto separado: `rl-memoria-td-20261202`; bucket propio: `gs://rl-memoria-td-20261202-artifacts`.
No se cambia el proyecto global de gcloud (puede seguir seleccionado el de NLP).
La cuenta de servicio del piloto tiene acceso a objetos solo en este bucket.

`cloud_startup.sh` usa una copia congelada del código, ejecuta tests antes de entrenar,
sincroniza resultados cada 45 segundos, tiene timeout del piloto y apaga la VM al terminar
o fallar. La creación de VM debe agregar un límite externo de dos horas.
No usa ni modifica la VM ni el bucket de las compañeras.

Incidente de infraestructura: el primer arranque no entrenó porque PowerShell
interpretó una coma de `--metadata` como separación de argumentos y contaminó el
nombre del bucket. En PowerShell, pasar el argumento completo entre comillas:
`'--metadata=artifact-bucket=gs://BUCKET,source-commit=COMMIT'`.
El startup ahora valida ese campo y sube también el log de tests cuando fallan.
El siguiente intento detectó una dependencia de compilación ausente en el índice
exclusivo de PyTorch. Se corrigió usando PyPI para dependencias y fijando
`torch==2.9.1+cpu` con el índice adicional oficial de PyTorch.
La copia del commit `7284a11` pasó **22 tests en Linux en 9.17 s** antes de iniciar
el piloto. Estos incidentes son preparación de infraestructura, no corridas de RL.

Windows local: `.venv/Scripts/python.exe`; Linux sin pantalla: anteponer `xvfb-run -a`.
La carpeta `runs/` está ignorada; los resultados de análisis pequeños se versionan por separado.

Para resumir una descarga del piloto:

```bash
python -m experiments.memory_diagnostics.summarize_suite runs/memory_diagnostics/pilot_cloud --out results/memory_diagnostics/pilot_2026_12_03
python -m experiments.memory_diagnostics.compare runs/memory_diagnostics/pilot_cloud --out results/memory_diagnostics/pilot_2026_12_03
```

`compare` contrasta A3 contra A2, entropía del bit 3 contra 1, sin shaping contra goal,
y cada intervención contra observaciones normales. Pareo por semilla del laberinto
y del muestreo de acciones, no por orden de filas. Sus intervalos bootstrap expresan
incertidumbre sobre laberintos para políticas fijas: NO reemplazan las tres semillas
de entrenamiento ni corrigen las múltiples comparaciones exploratorias del piloto.
