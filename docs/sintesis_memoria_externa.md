# Memoria externa: síntesis para cerrar el TP

Actualización: 6/12/2026. Entrada única para los avances de Tizi posteriores al mail
de Fran. La rama de integración es **codex/marcas-vecinas**: contiene los lotes
previos, sin necesidad de integrar una rama por experimento. Los modelos grandes
están respaldados en GCP; el repo conserva código, protocolo y tablas compactas.

## Resultado central ya verificado

En la grilla 9×9 con movimientos válidos, PPO llega a **56,7%** al leer las marcas
de vecinos accesibles, frente a **30,7%** sin marcas y **28,3%** leyendo solo la
celda actual. La mejora aparece en las tres semillas (55,0 / 58,5 / 56,5%).
Todas las redes tienen once entradas, el mismo presupuesto de 1M y recompensa
sin shaping. Cada política se evaluó en 200 laberintos nuevos.

Ocultar solo las marcas vecinas al modelo entrenado con ellas reduce el éxito
a 20%. Las revisitas bajan de 82,7% sin marcas a 54,3% con vecinos. La regla
programada de preferir vecinos no visitados logra 61,5%; el aleatorio legal, 31,5%.
La regla no es aprendida. La caída por ocultar mezcla dependencia de información
y cambio de distribución, por lo que se interpreta junto con los controles entrenados.

**Último lote ya completo:** con lectura vecina común, escritura aprendida logró
42,5% frente a 34,2% sin marcas y 54,7% con marcado automático. Superó al control
sin marcas en las tres semillas (+17 / +4 / +4 puntos). Al impedir escribir cayó
a 27,2%. Es otro conjunto de evaluación: no mezclar esos porcentajes con los de arriba.

**Alcance:** beneficio de memoria automática y evidencia de escritura aprendida útil
en esta grilla; no explicación causal completa de la diferencia con MiniWorld.
El PR #24 de Anita ya aporta el código del antecedente 67%/44% y tablas con
66,7% para escritura aprendida, 43,7% sin memoria y 44,3% al ocultar las marcas
al agente entrenado con ellas. No incluye los CSV de esas nuevas evaluaciones:
son resultados reportados, todavía no auditados desde los datos por episodio.
Su grilla tiene habitaciones abiertas y 100 pasos; la nuestra usa un árbol de
81 celdas y 300 pasos. No son réplicas del mismo experimento.

**Aclaración para la comparación con MiniWorld:** el PR #24 ya permite leer
marcas vecinas en ambos entornos. Nuestro control de lectura actual frente a
vecina demuestra un mecanismo útil en nuestra grilla, pero no identifica la
causa de la diferencia entre los dos entornos de Anita. El límite de pasos,
los movimientos y la representación de la observación siguen siendo hipótesis
que requieren controles separados. Tampoco corresponde afirmar que en MiniWorld
las marcas nunca ayudan: su tabla reporta 88,7% con marcado automático y 82,0%
al ocultarlo.

## La historia experimental que conviene contar

| Pregunta | Evidencia | Interpretación |
|---|---|---|
| ¿La marca informa historia? | En MiniWorld automático posterior puede ser un 1 constante; ocultarlo puede perjudicar igualmente. | Caer al ocultar un sensor no prueba por sí solo memoria. |
| ¿Se reproduce una ventaja grande con protocolos comparables? | Lote grilla/MiniWorld, cuatro memorias × tres semillas, sin shaping: ganancias pequeñas e inestables. | No se puede asumir que cualquier marca ayude. |
| ¿Falta información de paredes? | Agregar pasajes reduce choques, pero PPO queda cerca del aleatorio. | Mejora perceptiva insuficiente para una búsqueda eficaz. |
| ¿Los choques explican todo? | Excluirlos mejora éxito, pero PPO queda por debajo del aleatorio legal en ese test. | Evitar paredes es solo parte de la dificultad. |
| ¿Importa dónde se lee la memoria? | Vecinos 56,7%, actual 28,3%, ninguna 30,7%; fuerte caída al ocultar vecinos. | La lectura espacial convierte el historial en información útil para elegir salidas. |
| ¿Aprende a escribir con esa lectura? | Learned 42,5%, none 34,2%, automatic 54,7%; learned cae a 27,2% sin escritura. | Aprende a usar memoria escrita, con menor eficacia y más variabilidad que automatic. |

**No graficar los porcentajes de lotes diferentes como una sola curva de mejora:**
se usaron tests nuevos y cambiaron contratos de observación/acción. Las conclusiones
se apoyan en comparaciones internas de cada lote, con presupuestos iguales.

## Enlace con la materia

- **POMDP y representación de observación:** la marca actual no identifica qué
  salida conduce a una celda visitada; la lectura vecina aporta esa información.
  Referencia: Clase 3, p. 7. Aun así, no observamos el estado global completo.
- **PPO y actor-crítico:** misma configuración al comparar; políticas estocásticas,
  presupuesto y semillas controlados. Clase 10, p. 19. No se cambió de algoritmo
  para buscar un resultado favorable.
- **Exploración y recompensa lejana:** Clase 12,13, p. 2. Se separó evitar choques
  de elegir caminos y se incluyó una estrategia programada que usa los mismos sensores.
- **Reward shaping:** queda en la parte de MiniWorld ya trabajada por el grupo.
  Los lotes diagnósticos de esta síntesis no usan shaping, de modo que el efecto
  de leer vecinos no se atribuye a un cambio de recompensa. Los bonos de exploración
  vistos en Clase 12,13, pp. 12/35, quedan como extensión, no una búsqueda nueva.
- **Truncamiento:** tests sobre el buffer real verifican que el límite temporal
  conserva bootstrap y que un terminal verdadero lo corta. Este punto debe figurar
  como control técnico, retomando la devolución del TP anterior.

La exclusión de acciones inválidas es una intervención de ingeniería documentada;
no se presenta como un contenido que necesariamente se haya enseñado en clase.

## Plan de cierre, con entrega el 6/12

1. Escribir ahora problema, hipótesis, ambientes, protocolo y diagnóstico. Usar el
   mail de Fran como base narrativa y sumar el resultado de lectura vecina.
2. La comparación final de escritura está **completa y auditada**. No iniciar
   nuevos entrenamientos antes de entregar; pasar a redacción e integración.
3. Incorporar ambos resultados positivos y sus límites, y revisar que el abstract y las
   conclusiones distingan memoria automática, escritura aprendida y controles.
4. Cerrar con límites: MiniWorld con poco margen de mejora en el escenario pequeño,
   lectura que puede ser constante o insuficiente, observación parcial, tres semillas
   y falta de una ablación controlada actual/vecinos equivalente en MiniWorld. Explicar qué está
   demostrado y qué queda como hipótesis.

Recomendación: el material ya permite empezar y terminar un informe sólido. La
última comparación completa la pregunta original, pero no conviene agregar ahora
LSTM nuevos, shaping nuevo, más bits, tamaños o arquitecturas. Son trabajos futuros.

## Qué leer y qué integrar

- [Resultado central de vecinos](../experiments/neighbor_marks/RESULTADOS.md).
- [Comparación final de escritura: resultados](../experiments/neighbor_writing/RESULTADOS.md).
- [Comparación de entornos](../experiments/matched_memory/RESULTADOS.md).
- [Información de paredes y curvas](../experiments/wall_information/RESULTADOS.md).
- [Movimientos válidos](../experiments/valid_actions/RESULTADOS.md).
- [Diagnóstico inicial y entropía del bit](../experiments/memory_diagnostics/RESULTADOS.md).

Los PR #21 (diagnóstico inicial), #22 y #23 (Fran) ya están integrados en main.
Esta rama incorpora main actualizado y conserva sus cambios. Falta **un único PR
de codex/marcas-vecinas a main** para los experimentos posteriores. Las ramas
anteriores son antecesoras; no requieren PR adicionales ni fueron borradas.

Orden recomendado: integrar este PR y después el #24 de Anita. Esta rama corrige
el import de `experiments/miniworld_memory.py` para que funcione tanto con main
actual como con el registro perezoso de entornos de #24. Antes de cerrar el #24,
revisar su conclusión sobre 100 frente a 300 pasos: es una hipótesis, no una
causa aislada experimentalmente, y falta compartir los datos de evaluación.

Verificación de integración del 6/12: main se incorporó sin conflictos. Una
fusión de prueba con el commit `b0e9a59` del #24 también quedó sin conflictos,
sin fusionar ese PR ni cambiar la rama de Anita. Pasaron 48 tests locales de
esta rama y 76 en la combinación con #24; incluyen grillas, memoria, máscaras
y bootstrap real de PPO/LSTM ante truncamiento. Se excluyeron los tests que
instancian MiniWorld/OpenGL en Windows; no es una validación del render 3D.
En la combinación también se verificaron los imports de `train`, `evaluate`
y `experiments.miniworld_memory`. Las validaciones Linux de los entrenamientos
siguen documentadas en cada lote.

La tabla de escritura de #23 se regeneró desde su script contra `results/runs`
y coincide con los valores documentados. Describe MiniWorld histórico, no la
escritura aprendida de los nuevos lotes de grilla. El asistente no aprobó ni fusionó PR.

Las ramas ya estaban publicadas en GitHub; eso no implica que los cambios estén
integrados en main ni que el grupo haya leído los resultados.

La última comparación arrancó el 5/12 a las 15:58 y la VM se apagó a las 16:20
(UTC−3), con nueve modelos completos, auditoría correcta y 66 tests Linux aprobados.
No se crearon ramas adicionales. El conector
de GitHub devolvió 403 al intentar abrir un borrador de PR; **la PR no fue creada**.
Puede abrirse desde [esta comparación única](https://github.com/frangiavarini/RL_TP_final/compare/main...codex/marcas-vecinas?expand=1).
Título sugerido: «Consolidar el diagnóstico de memoria y la lectura de marcas vecinas».
Descripción breve: «Reúne los controles de entornos, paredes y movimientos válidos,
y demuestra una mejora consistente al leer marcas vecinas (56,7% frente a 30,7%).
Incluye protocolo, resultados por semilla y auditorías. La escritura aprendida
llegó a 42,5% frente a 34,2% sin marcas y 54,7% automática, con caída a 27,2%
al impedir escribir. Leer docs/sintesis_memoria_externa.md.
Continúa #21 y #22, conserva el análisis de Fran en #23 y prepara la compatibilidad con #24».
