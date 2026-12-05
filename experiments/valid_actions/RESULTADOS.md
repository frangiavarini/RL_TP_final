# Excluir movimientos imposibles mejora el éxito, pero no alcanza al control aleatorio

Lote completo del 5/12/2026: 18 modelos, 18.008.064 transiciones, 36 evaluaciones
y 7.200 episodios, más 400 de controles aleatorios. Los 53 tests pasaron antes de
entrenar. Salida 0 y VM detenida a las 11:29:24 de Argentina, tras unos 31 minutos
y medio. Código de entrenamiento congelado: `a887f73`.

Se verificaron los hashes de los 18 modelos, las medias contra cada CSV, las
semillas y distancias iniciales comunes, los presupuestos, los finales de episodio
y cero colisiones en **todos** los episodios con máscara legal. Datos compactos y
contrastes por semilla en `results/valid_actions/2026_12_05/`.

## Resultado principal

Ambos brazos reciben posición, marca y cuatro direcciones transitables. Usan la
misma implementación MaskablePPO; solo cambia si la máscara permite todos los
movimientos o únicamente los transitables. La recompensa sigue siendo +1 al éxito,
sin shaping. No se interpreta evitar paredes mediante la máscara como algo aprendido.

| Agente | Todas las acciones | Solo movimientos transitables |
|---|---:|---:|
| Sin marcas | 23,50 ± 6,14% | 32,67 ± 2,25% |
| Escritura aprendida | 25,67 ± 3,82% | 29,83 ± 1,44% |
| Marca automática anterior | 24,17 ± 0,29% | 33,67 ± 1,26% |
| Aleatorio | 27,50% | 39,00% |

Media ± desvío muestral entre tres semillas entrenadas, 200 episodios por modelo.
Cada aleatorio tiene 200 episodios con una secuencia de acciones; no tiene tres
réplicas de entrenamiento ni una estimación de dispersión equivalente. El test
usa semillas nuevas (12.000.000/13.000.000): no comparar porcentajes directamente
con el test del lote anterior ni interpretar su diferencia como cambio del agente.

Sin marcas, excluir choques mejora +7,0 / +6,5 / +14,0 puntos según semilla. Con
marca automática, +8,5 / +11,0 / +9,0. Con escritura aprendida, +2,5 / +10,0 / 0.
La mejora es consistente en none y auto_before, pero sus medias todavía quedan
por debajo del aleatorio legal. No se afirma significancia estadística contra ese
control con una sola secuencia aleatoria ni se generaliza a otras configuraciones.

## ¿Se usa la memoria?

| Condición con acciones legales | Marcas visibles | Marcas ocultas |
|---|---:|---:|
| Escritura aprendida | 29,83% | 29,67% |
| Marca automática anterior | 33,67% | 32,67% |

En learned, prohibir escribir coincide con ocultar las marcas en los resultados
de navegación episodio por episodio. Ocultarlas cambia -2,0 / +1,0 / +0,5 puntos
según semilla: no hay una contribución positiva consistente. Learned también queda
por debajo de none en las tres semillas legales (-6,0 / -1,0 / -1,5 puntos).
Auto_before supera a none por un punto promedio, pero cambia de signo entre
semillas (-2,5 / +2,5 / +3,0). No alcanza para presentar una ventaja robusta.

Las revisitas siguen altas: 85,5% sin marcas, 86,1% con escritura aprendida,
85,3% con marca automática y 85,1% en aleatorio legal. Los pasos medios sobre
todos los episodios son 236,1 / 240,7 / 235,4 frente a 224,5 en aleatorio legal.
Son consistentes con exploración poco eficiente; no identifican por sí solos su causa.

## Qué cambia en la interpretación del TP

Los choques eran parte del problema, pero eliminarlos no produjo una ventaja
convincente sobre búsqueda aleatoria ni un beneficio claro de las marcas. Esto
descarta una explicación suficiente basada únicamente en aprender a evitar paredes.
No demuestra que PPO o la memoria externa sean inútiles: es evidencia negativa
para este contrato de observación, presupuesto y configuración.

El siguiente punto a resolver es la discrepancia con el 67%/44% original. Si no
se recupera ese código, conviene revisar la información que se lee: actualmente
la marca describe solo la celda actual, no qué salidas llevan a celdas visitadas.
Una prueba posterior puede comparar marca actual frente a marcas vecinas con
marcado automático, conservando acciones legales y control aleatorio. Sería otra
tarea observacional y debe declararse como tal. No se lanzó ese experimento.

## Reproducción del análisis

```powershell
.venv/Scripts/python.exe -m experiments.valid_actions.analyze runs/valid_actions/cloud_20261205 --out results/valid_actions/2026_12_05
```

El analizador falla ante un lote incompleto, modelos con hash distinto, cambios de
semillas o resúmenes incompatibles con los episodios. Los artefactos crudos están en
`gs://rl-memoria-td-20261202-artifacts/valid-20261205/` y en la descarga local ignorada
por Git. El protocolo previo está en `README.md`.
