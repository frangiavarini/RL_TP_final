# Qué aporta este diagnóstico al TP

Actualizado el 04/12/2026. Rama `codex/diagnostico-memoria`.
Este documento complementa `docs/resultados.md`; no reemplaza las corridas del grupo.

**Estado final verificado:** piloto, ocho controles y dos entrenamientos largos completos.
La VM `rl-memory-pilot` se apagó automáticamente el 04/12 a las **09:29:25 de Argentina**;
su estado es `TERMINATED`. No se iniciaron más recursos. Los resultados largos se
descargaron de `gs://rl-memoria-td-20261202-artifacts/followup/bit_entropy` a
`runs/memory_diagnostics/bit_entropy_cloud` y se auditaron: dos modelos, 18 comandos,
16 evaluaciones, 1.600 episodios y 4.001.792 transiciones reales de entrenamiento.
Las tablas, contrastes y curvas finales están en
`results/memory_diagnostics/bit_entropy_2026_12_04`.

## La pregunta que conviene defender

**¿Cuándo aporta información útil la memoria escrita en el ambiente, y cómo distinguimos
ese aporte de una política reactiva que ya sabe navegar?** No hace falta que A3 gane
para que el trabajo aporte. Una mejora debe aparecer en éxito o eficiencia y, además,
tener evidencia compatible con usar lo escrito.

A0 usa PPO sin marcas; A1 usa PPO recurrente con LSTM y sin marcas; A2 marca cada
celda automáticamente; A3 decide si escribe. A3 aquí es el nombre de una condición,
no el algoritmo A3C de las tutoriales. Una marca de un bit queda en 1; elegir 0 no la
borra. A2 ya conserva un historial completo de visitas, así que aprender cuándo
escribir no garantiza una ventaja. A3 además debe aprender a coordinar escritura,
lectura y movimiento con una señal de tarea compartida.

Los resultados históricos con cámara están cerca del techo en 3×3: en la tanda del
28/11, A0/A1/A2/A3 con shaping alcanzan 95,7/100/96,3/97,7% respectivamente.
Las cifras históricas tienen tres semillas y 2M pasos por corrida. Nuestros pilotos
tienen una semilla y 100k: **no se comparan como si tuvieran el mismo presupuesto**.
Los resultados de 2D 67% frente a 44% y MiniWorld ciego ~85% siguen siendo evidencia
reportada en el mail; este código no reproduce una implementación aún no disponible.

## Piloto nuevo: qué se ejecutó

15 entrenamientos completos, 1.505.280 transiciones reales en total, 76 evaluaciones
y 3.800 episodios. Cada condición usa los mismos 50 laberintos por tamaño y semillas
de acciones por episodio. Los fallos cuentan como 300 pasos. Todos los modelos,
configuraciones, logs y CSV por paso están descargados en
`runs/memory_diagnostics/pilot_cloud` y respaldados en el bucket propio.

| Observación / recompensa | Agente | Éxito 3×3 | Éxito 4×4 |
|---|---|---:|---:|
| Cámara / goal | A0 | 70% | 52% |
| Cámara / goal | A2 | 72% | 52% |
| Cámara / goal | A3 | 88% | 70% |
| Cámara / goal, entropía del bit ×3 | A3 | 80% | 48% |
| Cámara / none | A0 | 76% | 52% |
| Cámara / none | A2 | 78% | 52% |
| Cámara / none | A3 | 80% | 58% |
| Posición, orientación y marca actual / none | A0 | 50% | 26% |
| Igual | A1 | 38% | 34% |
| Igual | A2 | 40% | 26% |
| Igual | A3 | 52% | 36% |
| Posición, orientación, marcas vecinas y accesibilidad / none | A0 | 46% | 32% |
| Igual | A1 | 42% | 30% |
| Igual | A2 | 62% | 40% |
| Igual | A3 | 52% | 30% |

![Todas las condiciones del piloto](../../results/memory_diagnostics/pilot_2026_12_03/success.png)

Lectura: cambiar sensores cambia mucho la dificultad. En particular, el resultado
bajo de A1 con 100k no demuestra que la recurrencia no sirva; la corrida histórica
larga muestra otra situación. La caída general en 4×4 tampoco demuestra por sí sola
que falte memoria: crecen las distancias manteniendo 300 pasos y cambia la distribución
de observaciones. Es una prueba de transferencia, no un entrenamiento en 4×4.

Los intervalos pareados en `comparisons.json` describen variación entre laberintos
para estos modelos fijos. No cubren variación entre semillas de entrenamiento ni
corrigen la selección entre muchas comparaciones exploratorias.

## El hallazgo más claro: una ablación puede confundirnos

En A2 el entorno marca la celda de llegada **antes de entregar la observación**.
Si el agente solo recibe la marca actual, siempre ve 1. Esa entrada no distingue
una visita nueva de una repetida: A2 con `pose_marks` no tiene una memoria externa
informativa, aunque el mapa interno quede lleno de marcas.

Ocultar todo pone esa constante en 0 y también cambia la distribución de entrada.
Se agregó por eso `current_only`: mantener la marca actual, ocultar las demás en
imagen y vector, y conservar intacto el historial real para medirlo.

| A2 / sensores / tamaño | Normal | Todo oculto | Solo marca actual |
|---|---:|---:|---:|
| Posición / 3×3 | 40% | 32% | 40% |
| Posición / 4×4 | 26% | 26% | 26% |
| Vecindad / 3×3 | 62% | 56% | 54% |
| Vecindad / 4×4 | 40% | 36% | 34% |
| Cámara, goal / 3×3 | 72% | 76% | 76% |
| Cámara, goal / 4×4 | 52% | 48% | 48% |
| Cámara, none / 3×3 | 78% | 72% | 72% |
| Cámara, none / 4×4 | 52% | 44% | 50% |

En `pose_marks`, normal y `current_only` producen CSV de episodios **idénticos byte
por byte en ambos tamaños**. La caída de 40% a 32% al ocultar todo no puede usarse
como evidencia de memoria histórica en esa condición. En vecindad hay una señal
compatible con utilizar marcas vecinas, que necesita más entrenamiento y semillas.
Estos ocho controles se diseñaron después de iniciar el piloto y se informan como
análisis post hoc separado.

En A3/cámara/goal del piloto, ocultar marcas mantiene el éxito de 3×3 en 88%, pero
los pasos sobre todos los episodios pasan de 102,00 a 114,12. En 4×4 el éxito pasa de
70% a 80% y los pasos de 136,76 a 139,92. No alcanza con mirar una única métrica.
Bloquear escrituras y ocultar marcas dan exactamente los mismos resultados de tarea
en todos los A3 del piloto, como corresponde a observaciones sin marcas desde el inicio.
Una diferencia respecto de normal muestra sensibilidad a la entrada; no basta para
probar que aprendió un código de memoria útil.
Sobre los laberintos resueltos en ambas condiciones, ocultar las marcas de A3/goal
agrega 10,49 pasos en 3×3 (39 pares) y 8,66 en 4×4 (32 pares). Los intervalos bootstrap
del piloto incluyen cero en ambos casos: es una señal exploratoria, no evidencia concluyente.

## Qué significa reward shaping y si ya lo probaron

Sí: `goal` ya se usó en las corridas del grupo, y también hay corridas `none`.
`expl` está implementado, pero no encontramos una corrida que permita evaluarlo.

La recompensa original se recibe al llegar al objetivo. El shaping agrega una señal
intermedia basada en un potencial:

`r_entrenamiento = r_tarea + coef * (gamma * Phi(siguiente) - Phi(actual))`.

En `goal`, `Phi = -distancia_al_objetivo / distancia_máxima_del_mapa`, con distancia
calculada sobre la grilla accesible. Si el potencial pasa de -0,5 a -0,4, gamma=0,99
y coef=1, se agrega +0,104. Al pasar de -0,5 a -0,6, se agrega -0,094. Por el descuento,
quedarse en el mismo potencial negativo puede dar un término pequeño positivo;
no es simplemente «premiar cada paso que se acerca».

La forma potencial hace que los términos se cancelen en el retorno **descontado**,
con las condiciones de borde correctas. El código usa potencial cero en terminación
real, conserva el potencial en timeout y usa el mismo gamma que PPO. Esto no promete
igual velocidad ni estabilidad de aprendizaje con una red aproximada y presupuesto
finito. Tampoco hace comparable entre configuraciones la suma no descontada de
recompensas que se muestra en los logs.

Por eso se guardan por separado `return_base`, `return_shaping`, `return_training`,
éxito, pasos y revisitas. El shaping utiliza información del objetivo durante el
entrenamiento, pero esa posición no se agrega a la observación del actor.

## Relación con la materia y el trabajo de referencia

- **Bases de RL, clase 3, página PDF 7:** POMDP. La observación puede ser la misma
  en situaciones con historias distintas. LSTM conserva información internamente;
  una marca solo puede hacerlo si la observación permite leer una diferencia útil.
- **Actor-Crítico, clases 5–6, y tutoriales de Bellman/DQN:** el bootstrap estima
  continuación. La auditoría ejecuta PPO y RecurrentPPO: con r=1, gamma=0,9 y
  V(observación final)=7, un timeout conserva 7,3; una terminación real conserva 1.
  También distingue la observación final de la de reset. No reaparece el error del TP
  anterior. El feedback del docente es la referencia explícita sobre `truncated`;
  no atribuimos esa frase a una diapositiva que no la contiene.
  El pseudocódigo de A3C en la tutorial 5 de Actor-Crítico (página PDF 7) distingue
  explícitamente retorno inicial cero en terminal de V(estado final) en no terminal.
- **Gradientes de política avanzados, clase 10, página PDF 19:** PPO. La intervención
  conserva PPO y sus probabilidades de acción; cambia solo el peso de H(bit) en el
  término de entropía, manteniendo el peso de H(movimiento).
- **Actor-Crítico avanzado, clase 11, páginas PDF 8 y 10; exploración, clases 12–13:**
  relación entre entropía y exploración. Aumentar H(bit) favorece diversidad de
  decisiones de escritura, no necesariamente marcas informativas. No convertimos
  el algoritmo en SAC ni agregamos una recompensa por escribir.
- **Transfer learning, clase 25:** distinguir aprender en una distribución de probar
  otra. La evaluación 4×4 usa modelos entrenados en 3×3 y se informa como transferencia.

De [Cool Antz](https://jerecoder.github.io/cool-antz/) tomamos tres ideas metodológicas:
separar actividad/recompensa de completar la tarea; registrar intentos fallidos;
intervenir sobre la escritura para estudiar el mecanismo. Su entorno exige ciclos
de búsqueda, regreso y nuevas entregas, con actor local y crítico centralizado.
Nuestro objetivo termina al encontrar una vez el cubo: esa diferencia puede hacer
menos necesaria la memoria. La sugerencia de una tarea con revisitas deliberadas
es una inferencia para nuestro TP, no una réplica de sus resultados.

## Seguimiento largo: más entropía no mejoró la tarea

Se entrenaron desde cero dos A3 con cámara y shaping `goal`, semilla 0, pesos de
entropía del bit 1 y 3. Cada uno completó 2.000.896 transiciones (~76 minutos), en
paralelo. Evaluación: 100 laberintos nuevos por tamaño/intervención; estos laberintos
son distintos de los del piloto. Comparar ambos modelos finales entre sí, no atribuir
toda diferencia respecto del piloto al presupuesto porque también cambia el test.

| Peso de entropía del bit | Tamaño | Éxito | Pasos, incluidos fallos | Acciones que escriben |
|---|---|---:|---:|---:|
| 1 (control) | 3×3 | 95% | 51,39 | 21,1% |
| 3 | 3×3 | 95% | 68,77 | 42,9% |
| 1 (control) | 4×4 | 82% | 108,92 | 21,6% |
| 3 | 4×4 | 71% | 127,78 | 47,6% |

El peso 3 mantiene una entropía mayor y escribe más, pero no mejora el éxito ni los
pasos medios. En los 90 laberintos de 3×3 resueltos por ambos, usa 18,92 pasos más
(IC bootstrap pareado 95%: 4,00 a 34,72). En 4×4 pierde 11 puntos de éxito respecto
del control (IC sobre laberintos: -20 a -2 puntos). Son comparaciones entre dos
políticas fijas con **una semilla de entrenamiento**, no evidencia de superioridad
robusta entre entrenamientos. La entropía del control cae, pero esta corrida no
reproduce el colapso casi a cero observado en una semilla histórica.

Al ocultar marcas en 3×3, el control pasa de 95% a 90% y el peso 3 de 95% a 82%:
hay mayor dependencia de esa entrada en el peso 3, sin una mejora de la tarea.
En 4×4, ocultarlas cambia 82% a 86% para el control y 71% a 69% para el peso 3.
No aparece una ventaja de memoria consistente al aumentar el tamaño. Marcas aleatorias
perjudican a ambos; eso también cambia la distribución de observaciones y no demuestra
por sí solo una memoria útil. `hidden` y `no_write` coinciden en los resultados de tarea
de todos los episodios, comprobado por la auditoría.

![Curvas del seguimiento largo](../../results/memory_diagnostics/bit_entropy_2026_12_04/training.png)

Esta fase compara dos variantes de A3; no contiene un A2 nuevo de 2M y, por lo tanto,
no permite afirmar que mejorar la exploración haga que A3 supere a A2.

## Próximo trabajo que más aporta

1. Registrar el seguimiento de entropía como resultado negativo: más escritura y
   mayor dependencia de marcas en 3×3 no se tradujeron en una mejor tarea. No seguir
   aumentando ese peso sin una hipótesis nueva.
2. Replicar únicamente una comparación prometedora con al menos tres semillas y
   test separado. No lanzar la matriz completa de 90M pasos por defecto.
3. Para continuar sin cámara, priorizar **lectura de vecindad** o definir explícitamente
   una lectura de la marca previa a actualizarla. Mantener la misma observación para
   todos los agentes comparados. Coordinar esto con el código no publicado de Anita.
4. Si se agranda el laberinto, evaluar todos los agentes con el mismo horizonte.
   Agregar luego otro horizonte como condición separada. Para separar falta de memoria
   de mala transferencia, hará falta también un control entrenado en el tamaño grande.
5. Si el problema sigue resolviéndose reactivamente, una tarea que exija regresar o
   reutilizar una ruta puede ser más informativa que seguir agregando bits. Primero
   cerrar los controles actuales; no cambiar a la vez entorno, sensores y algoritmo.

## Reproducibilidad, integración y créditos

La auditoría del piloto verificó hashes de los 15 modelos, 91 comandos completos,
coincidencia entre resúmenes y episodios, y todos los registros por paso. El código
del piloto es `7284a11`; el seguimiento y sus controles usan `9a6cd0e`.
La validación Linux previa al piloto pasó 22 tests; la del seguimiento pasó 25.
La batería nueva aislada también pasó en Windows, pero la batería completa allí
presentó un fallo nativo de Pyglet/OpenGL, documentado sin atribuirlo al aprendizaje.

Los scripts nuevos viven en `experiments/memory_diagnostics`; los resultados pequeños
en `results/memory_diagnostics`. No se editan el ambiente, los entrenadores ni las
configuraciones originales. No se hizo push ni merge. Así Anita puede publicar sus
cambios y después integrar este diagnóstico con poco solapamiento.

Un bucket `gs://...` es almacenamiento de archivos en Google Cloud, no una VM.
`gs://migas-de-pan-runs` guarda los modelos del grupo; todavía falta acceso a esos
modelos para reevaluarlos en 4×4. La nueva infraestructura usa el proyecto separado
`rl-memoria-td-20261202` y su bucket privado `rl-memoria-td-20261202-artifacts`.
El proyecto global de tu terminal puede seguir siendo el de NLP: los comandos
del experimento especifican el proyecto de RL explícitamente.

El piloto se apagó solo tras unos 44 minutos de VM en el arranque que completó las
corridas. El seguimiento tiene timeout interno y límite externo de dos horas por
arranque; esos límites se aplican aunque el chat se interrumpa. La VM tiene CPU,
no GPU. El seguimiento completo usó unos 88 minutos de VM y quedó apagado.
El saldo exacto restante de los créditos no está verificado: tiempo de VM
y una estimación de tarifa no equivalen a una factura. El disco y el bucket pueden
generar un cargo pequeño aun con la VM apagada.
La [tarifa de referencia publicada para c2d-highcpu-16](https://cloud.google.com/products/compute/pricing/compute-optimized?hl=en)
es USD 0,599696/h en Iowa sin compromiso: un bloque de dos horas supone aproximadamente
USD 1,20 de cómputo, excluyendo disco, almacenamiento, transferencias e impuestos.

Comandos de auditoría y análisis (desde la raíz; no requieren cloud):

```powershell
.venv/Scripts/python.exe -m experiments.memory_diagnostics.audit_results runs/memory_diagnostics/pilot_cloud --out results/memory_diagnostics/pilot_2026_12_03/integrity.json
.venv/Scripts/python.exe -m experiments.memory_diagnostics.analyze_controls runs/memory_diagnostics/pilot_cloud runs/memory_diagnostics/readout_controls --out results/memory_diagnostics/readout_controls_2026_12_04
```
