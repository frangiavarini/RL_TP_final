# Diagnóstico del lote de paredes (5/12/2026)

Las 24 corridas terminaron: 24.010.752 transiciones, 48 evaluaciones y 9.600 episodios,
más 400 de controles aleatorios. Salida 0; VM detenida a las 03:29 de Argentina,
28 minutos después del inicio. Se descargaron los artefactos y verificaron hashes
de los 24 modelos, semillas, medias de CSV y terminaciones.

| Memoria | Sin paredes: éxito | Con paredes: éxito |
|---|---:|---:|
| Ninguna | 27,67 ± 3,21% | 29,67 ± 0,58% |
| Aprendida | 25,50 ± 1,80% | 24,67 ± 2,75% |
| Automática anterior | 28,00 ± 2,00% | 27,50 ± 0,50% |
| Automática posterior | 23,50 ± 1,00% | 27,17 ± 1,89% |

Media ± desvío muestral entre tres semillas, 200 episodios por semilla.
Aleatorio uniforme: 27%; aleatorio entre movimientos transitables: 32,5%.
Estos controles tienen una sola secuencia de muestreo de acciones y 200 episodios;
no se afirma significancia estadística de diferencias pequeñas.

Con paredes, ocultar las marcas aprendidas da 25% frente a 24,67% normal. Sin paredes,
27,5% frente a 25,5%. No se observa una contribución positiva clara de esa memoria.
Ninguno de estos resultados constituye una réplica del 67%/44% del mail.

## Curvas y recorridos

`diagnose.py` extrae todas las curvas TensorBoard. El gráfico muestra las doce
corridas con paredes. El promedio de las primeras/últimas veinte mediciones de
recompensa de entrenamiento es 22,30%/22,75%: no hay crecimiento sostenido claro.
La recompensa episódica es binaria aquí, pero estas son medias móviles de entrenamiento,
no el test. La varianza explicada del crítico es inestable y frecuentemente negativa;
es una señal de mal ajuste a esos targets, no prueba por sí sola de un bug.

![Curvas](../../results/wall_information/2026_12_05/curves.png)

Se fijaron antes de inspeccionar recorridos: semilla de entrenamiento 0, agentes
none/learned, paredes blind/local, primeros diez episodios del test anterior. Son
40 episodios de diagnóstico, **no** una estimación nueva de rendimiento general.
En esos episodios, con paredes, la probabilidad media asignada a movimientos
inválidos fue 36,4% (none) y 36,7% (learned). Las colisiones observadas fueron
35,3% y 35,1%. Aproximadamente 51,2%/45,3% de los desplazamientos invirtieron el
desplazamiento anterior; volver atrás puede ser necesario en un callejón sin salida,
por lo que esta métrica no identifica por sí sola un error de navegación.

La figura muestra siempre el primer episodio de cada variante; las líneas superpuestas
no representan la cantidad de visitas. El CSV conserva cada paso.

![Recorridos](../../results/wall_information/2026_12_05/trajectories.png)

## Decisión

Excluir movimientos imposibles en una comparación controlada separa la elección
de caminos del aprendizaje de evitar paredes. Se mantienen recompensa, información,
red y presupuesto. No se agrega shaping ni otra memoria simultáneamente.
El protocolo está en `../valid_actions/README.md`.
El resultado aún no explica causalmente toda la diferencia entre grilla y MiniWorld.
