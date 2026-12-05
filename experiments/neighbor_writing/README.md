# Última comparación: ¿aprende a escribir con una lectura útil?

La lectura vecina con marcado automático llegó a 56,7% frente a 30,7% sin marcas,
en tres semillas. Falta cerrar la pregunta original de escritura aprendida. Con
entrega el 6/12, este es el último lote planificado; el informe se escribe en paralelo
y no depende de un resultado favorable. No se hacen búsquedas de hiperparámetros.

## Protocolo previo

9 modelos: none / automatic / learned × semillas 0, 1, 2. Cada uno usa 1M de pasos
(1.000.448 efectivos), cuatro entornos, PPO idéntico, once sensores, movimientos
válidos, grilla 9×9 nueva por episodio, horizonte 300 y +1 solo al éxito. Sin shaping.
La lectura incluye posición, marca actual, cuatro pasajes y cuatro marcas vecinas
accesibles. Los canales de marcas se mantienen en cero para none.

Para igualar el momento de escritura, ambos agentes con marcas siguen este orden:
**escribir en la celda de salida → moverse → leer llegada y vecinos**. Automatic
fuerza el bit a 1; learned elige el bit. Todos comienzan sin marcas. El bit de
movimiento/escritura mantiene la misma distribución MultiDiscrete([4,2]). No hay
costo por escribir ni ventaja por ahorrar marcas en la recompensa.

Tests de tres semillas verifican que learned escribiendo siempre sea idéntico a
automatic y que automatic conserve las observaciones/recompensas del experimento
anterior de vecinos bajo acciones válidas. La tabla de marcas puede diferir en la
celda actual recién alcanzada, que aún no se escribió en este orden; esa diferencia
no cambia la lectura previa de esa celda ni los vecinos. No se mezclan dos órdenes
de lectura/escritura dentro de la comparación final.

Test nuevo, 200 episodios por política/intervención, semillas ambiente
16.000.000–16.000.199 y acciones 17.000.000–17.000.199. Modelos finales recargados,
acciones estocásticas y sin elegir checkpoints. Normal para todos; hidden y
hide_neighbors para automatic/learned; no_write solo para learned. Total: 24
evaluaciones y 4.800 episodios. Aleatorio legal y regla de preferir vecinos no
visitados aportan otros 400 episodios sobre los mismos laberintos.

Se comparan éxito y pasos/revisitas entre semillas, dependencia de la lectura,
tasa de escritura y mapas guardados por el ambiente cuando se inspeccionen trayectorias.
`write_rate` mide escrituras ejecutadas: automatic vale 1 y learned/no_write vale 0.
`observed_one_rate` corresponde solo al bit actual. El código no guarda mapas finales
por episodio en este lote; no se atribuirán significados visuales a las marcas sin
una inspección adicional de los modelos.

## Interpretación y cierre

- Si learned alcanza automatic y supera none, hay evidencia de aprender una
  política útil con escritura; leer los controles para evaluar el mecanismo.
- Si learned escribe casi siempre, puede haber aprendido una política válida
  aunque redundante, sin codificación sofisticada de significados.
- Si learned queda atrás, separar el beneficio demostrado de la memoria automática
  de la dificultad de aprender escritura y navegación simultáneamente.
- Una caída al ocultar marcas combina dependencia de la lectura y cambio de
  distribución; usar también los agentes entrenados sin marcas y no_write.

No interpretar mejor rendimiento como beneficio de ahorrar escrituras: no hay
costo de escritura. No afirmar transferencia a MiniWorld ni réplica del 67/44 del mail.
No abrir nuevas arquitecturas, shaping, tamaños o colores antes de la entrega.

## Operación

```powershell
.venv/Scripts/python.exe -m experiments.neighbor_writing.suite --out runs/neighbor_writing/batch --workers 4
```

VM CPU existente, máximo cuatro trabajos, límite externo una hora y timeout interno
45 minutos, con apagado y respaldos automáticos. Prefijo independiente
`gs://rl-memoria-td-20261202-artifacts/writing-20261205/`. No depende del chat/PC.
La suite estima presupuesto con dos pruebas cortas y audita/agrega resultados al
terminar. Un error o timeout se declara incompleto, no resultado de aprendizaje.

```powershell
gcloud storage rsync -r gs://rl-memoria-td-20261202-artifacts/writing-20261205 runs/neighbor_writing/cloud_20261205
.venv/Scripts/python.exe -m experiments.neighbor_writing.analyze runs/neighbor_writing/cloud_20261205/runs/batch --out results/neighbor_writing/2026_12_05
```

Exigir exit_code 0, status complete con nueve trabajos y analysis/integrity.json.
Todo se integra desde la rama existente `codex/marcas-vecinas`.

## Lanzamiento

Código congelado `65170a3`. VM iniciada el 5/12/2026 a las **15:58:28** de Argentina;
corte externo a las **16:58:28**. Pasaron **66 tests en Linux**, en 34,70 segundos.
Los resultados del lote se mantienen pendientes hasta verificar estado, código de
salida y auditoría. El resultado de vecinos anterior ya está completo y respaldado.
