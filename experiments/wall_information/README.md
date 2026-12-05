# ¿La falta de información de paredes limita el aprendizaje en la grilla?

Lote nocturno del 05/12/2026, rama `codex/informacion-paredes`.
Motivación: el lote anterior dejó PPO cerca del aleatorio en la grilla; aún no se
recuperó la implementación original del resultado 67/44. Este experimento prueba
una hipótesis concreta sobre la observación, no intenta replicar ese número.

## Comparación cerrada

24 modelos: dos contratos de paredes × cuatro condiciones de memoria × tres semillas
(0, 1, 2), 1M transiciones solicitadas por modelo, mismos hiperparámetros de PPO.

- `blind`: posición, bit de memoria y cuatro canales constantes en cero.
- `local`: igual, pero los cuatro canales indican si se puede mover N/E/S/O.
- Memoria: `none`, `learned`, `auto_before`, `auto_after`, con la semántica del lote anterior.

Ambas variantes tienen exactamente siete entradas y la misma MLP, espacios de acción,
generación de mapas, recompensa (+1 al éxito), horizonte (300), presupuesto y semillas.
Los sensores de paredes se entregan por igual a las cuatro condiciones de memoria.
No se revela el objetivo ni el mapa global, ni se enmascaran las acciones de PPO.
Los tests verifican que solo cambien los cuatro canales de sensores, no la dinámica,
las marcas, las recompensas ni las demás observaciones.

El control ciego se reentrena porque ahora también tiene siete entradas: comparar
directamente contra el modelo anterior de tres entradas confundiría información con
arquitectura. El runner anterior mantiene sus valores predeterminados; sus modelos,
salidas y código congelado en cloud no se sobrescriben.

## Evaluación

200 episodios por política/intervención, semillas de ambiente 10.000.000–10.000.199 y
acciones 11.000.000–11.000.199. Son un test nuevo, distinto de los lotes anteriores.
Modelo final recargado desde disco; acciones muestreadas, sin selección de checkpoint.

`normal` para todos, `hidden` para las tres condiciones con marcas y `no_write` para
escritura aprendida: 48 evaluaciones y 9.600 episodios. En `hidden` se oculta solo la
marca, conservando los sensores de paredes. Se registran éxito, pasos de todos los
episodios, revisitas, cobertura, bloqueos, escritura y frecuencia del bit leído.

Dos controles adicionales de 200 episodios cada uno:

1. Política aleatoria uniforme sobre las cuatro direcciones.
2. Política aleatoria que elige uniformemente entre direcciones transitables, sin memoria.

El segundo control ayuda a distinguir el beneficio inmediato de evitar paredes de
una estrategia de búsqueda aprendida. No modifica el conjunto de acciones de PPO.

## Lectura prevista de los resultados

- Si paredes mejora mucho incluso sin marcas, la observación previa era una limitación
  relevante de aprendizaje. No atribuir esa mejora a memoria.
- Para medir aporte de marcas, comparar learned/auto_before contra none **dentro del
  mismo contrato de paredes**, y revisar hidden/no_write y las tres semillas.
- Auto_after sigue siendo un control constante: una caída al ocultar su bit no prueba
  memoria histórica.
- Comparar con la política aleatoria de acciones transitables. Si PPO solo alcanza
  ese nivel, no presentarlo como una búsqueda sofisticada.
- Ningún resultado de esta grilla explica por sí solo todas las diferencias con MiniWorld.

## Ejecución autónoma

Se reutiliza la VM CPU `rl-memory-pilot`, proyecto `rl-memoria-td-20261202`, zona
`us-central1-a`. No se crea GPU ni se cambia el proyecto global de gcloud.
Límite externo: **dos horas**, STOP y sin reinicio automático. Timeout interno: 100
minutos. A la tarifa de referencia de ~USD 0,60/h, el techo de cómputo es ~USD 1,20;
almacenamiento y transferencias son adicionales. No es una verificación del saldo.

El servicio arranca desde metadata, corre tests, dos smoke tests de 16.384 pasos y
un control de tiempo estimado antes de iniciar la matriz. Guarda checkpoints a 250k,
500k, 750k y 1M, además del modelo final; sube snapshots estables aproximadamente cada
90 segundos más el tiempo de copia. Al terminar o fallar respalda el estado y se apaga.
No depende del chat, de SSH ni de la PC del usuario.

Salidas: `gs://rl-memoria-td-20261202-artifacts/walls-20261205/`.
Consultar `tests.log`, `exit.json`, `runs/batch/status.json`, `summary.csv` y
`aggregates.json`. Este último solo incluye grupos con las tres semillas completas.
Finalización correcta: exit_code 0, state complete y 24 trabajos con ok true.
Los artefactos previos quedan en otros prefijos y no se modifican.

### Lanzamiento verificado (5 de diciembre de 2026)

Código congelado: `ea6c186d1dca674560b7bbb50d46969756992db1`.
Inicio de la VM: 03:01:08 de Argentina; límite externo: 05:01:08.
Pasaron los **44 tests en Linux** y los dos smoke tests. La estimación preventiva
fue de 3.473 segundos (58 minutos), por debajo del límite interno de 100 minutos.
Se verificaron cuatro entrenamientos simultáneos con 524.288 pasos cada uno y
el respaldo de `estimate.json` en el bucket. Esto acredita el arranque y el respaldo,
no la finalización: consultar `status.json` y `exit.json` para el resultado final.

```powershell
gcloud compute instances describe rl-memory-pilot --project=rl-memoria-td-20261202 --zone=us-central1-a --format="value(status)"
gcloud storage cat gs://rl-memoria-td-20261202-artifacts/walls-20261205/runs/batch/status.json
gcloud storage rsync -r gs://rl-memoria-td-20261202-artifacts/walls-20261205 runs/wall_information/cloud_20261205
```
