# Borrador breve para Gaby

Enviar una vez confirmado el inicio de la última comparación. No enviado desde
esta sesión. Ajustar «estamos cerrando» por «cerramos» y agregar una frase con el
resultado si ya terminó.

Hola Gaby, ¿cómo estás?

Sumamos un resultado a lo que contó Fran: en la grilla, con marcado automático,
PPO logra 56,7% de éxito leyendo también las marcas vecinas, frente a 30,7% sin
marcas y 28,3% leyendo solo la celda actual. Usamos tres semillas, 1M de pasos y
200 laberintos nuevos por modelo, manteniendo red, recompensa y acciones válidas.
Al ocultar solo las marcas vecinas, baja a 20%. Una regla programada que prioriza
vecinos no visitados alcanza 61,5%.

Esto apunta a la forma de leer la memoria como un factor importante, aunque todavía
no explica por completo la diferencia con MiniWorld. Estamos cerrando una última
comparación de escritura aprendida contra automática con esa misma lectura.

Como entregamos mañana, nuestra idea es cerrar los experimentos ahí y concentrarnos
en el informe. ¿Te parece adecuado ese alcance, o hay algún control indispensable
que nos esté faltando?

¡Gracias!
