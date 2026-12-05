# Borrador para Gaby: contexto y cierre experimental

Última comparación completa y auditada. Borrador actualizado, **no enviado**.

Hola Gaby, ¿cómo estás?

Sumamos avances a lo que contó Fran. En esta parte del TP usamos una grilla 9×9
con un laberinto nuevo en cada episodio: el agente tiene que encontrar un objetivo
cuya ubicación no conoce. No recibe imágenes; observa su posición, los pasajes
disponibles y, según la variante, señales que quedan en los lugares por donde pasó.
El entorno detecta la llegada al objetivo, da recompensa +1 y termina el episodio;
si no lo encuentra en 300 pasos, se corta por tiempo.
La pregunta es si esas señales pueden funcionar como memoria externa y ayudarlo
a explorar sin volver tantas veces a los mismos lugares.

Comparamos dos maneras de dejar esas señales: en el **marcado automático**, el
entorno marca cada celda visitada; en la **escritura aprendida**, el agente elige
en cada paso tanto el movimiento como si deja o no una marca. Las marcas persisten
durante ese episodio y se borran al comenzar otro. También usamos un agente sin marcas.

Primero estudiamos qué información conviene leer, usando marcado automático. Con
PPO, observar únicamente si la celda actual estaba marcada dio 28,3% de éxito,
frente a 30,7% sin marcas. Al permitirle leer también si las celdas vecinas accesibles
estaban marcadas, llegó a 56,7%. Así puede distinguir qué salidas llevan a lugares
ya visitados. Usamos tres semillas de entrenamiento, 1M de pasos y 200 laberintos
nuevos por modelo, manteniendo red, recompensa y movimientos válidos.

Al ocultar solo las marcas vecinas al agente ya entrenado, baja a 20%. Como referencia,
una regla programada —sin aprendizaje— que prefiere vecinos no visitados alcanza
61,5%. La intervención de ocultar también cambia las observaciones que recibe la
política, por lo que la interpretamos junto con la comparación entre agentes.

Después completamos la comparación de escritura aprendida contra automática con
esa lectura vecina y el mismo orden de escritura. En un nuevo conjunto de evaluación,
la aprendida llegó a 42,5%, frente a 34,2% sin marcas y 54,7% automática. Mejoró
sobre no tener marcas en las tres semillas, aunque con magnitudes diferentes. Al
impedirle escribir cayó a 27,2%. Mantuvimos tres semillas, 1M de pasos y 200 episodios
por modelo, sin reward shaping.

La conclusión es que leer información espacial útil permite aprovechar la memoria;
aprender a escribir también ayuda en esta configuración, pero sigue por debajo del
marcado automático. Esto aporta una explicación candidata sobre la observación,
aunque no demuestra por sí solo toda la diferencia con MiniWorld.

Como entregamos mañana, nuestra idea es cerrar los experimentos acá y concentrarnos
en el informe. ¿Te parece adecuado ese alcance, o hay algún control indispensable
que nos esté faltando?

¡Gracias!
