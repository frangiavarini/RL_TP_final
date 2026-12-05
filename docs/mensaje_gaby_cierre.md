# Borrador para Gaby: contexto y cierre experimental

La última comparación ya arrancó. No enviado desde esta sesión. Ajustar «estamos
cerrando» por «cerramos» y agregar una frase con el resultado si ya terminó.

Hola Gaby, ¿cómo estás?

Sumamos avances a lo que contó Fran. En esta parte del TP usamos una grilla 9×9
con un laberinto nuevo en cada episodio: el agente tiene que encontrar un objetivo
cuya ubicación no conoce. No recibe imágenes; observa su posición, los pasajes
disponibles y, según la variante, señales que quedan en los lugares por donde pasó.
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

Esto apunta a la forma de leer la memoria como un factor importante, aunque todavía
no explica por completo la diferencia con MiniWorld. Estamos cerrando una última
comparación de escritura aprendida contra automática con esa misma lectura.

Como entregamos mañana, nuestra idea es cerrar los experimentos ahí y concentrarnos
en el informe. ¿Te parece adecuado ese alcance, o hay algún control indispensable
que nos esté faltando?

¡Gracias!
