# Borrador para complementar el mail de Fran

Resultados verificados. **No enviado.**

Hola Gaby, ¿cómo estás?

Sumamos una actualización al mail de Fran. Seguimos con la grilla 9×9, donde el
agente busca un objetivo oculto en un laberinto nuevo por episodio. No recibe
imágenes, pero sí su posición y los pasajes disponibles. Las marcas son un bit
por celda: el entorno las deja al pasar en la variante automática; en la aprendida,
el agente decide cuándo dejarlas. Se conservan durante el episodio.

Encontramos que importa mucho dónde puede leerlas. Con marcado automático, leer
solo la celda actual no aportaba una ventaja clara; al agregar las marcas de los
vecinos accesibles, PPO llegó a 56,7% frente a 30,7% sin marcas. Esa información
permite distinguir salidas hacia lugares ya visitados.

Después comparamos escritura automática y aprendida con esa misma lectura. En
otro conjunto de evaluación, la aprendida logró 42,5%, frente a 34,2% sin marcas
y 54,7% automática. Al impedirle escribir cayó a 27,2%. Como referencia, una regla
programada que prefiere vecinos no visitados alcanzó 66%.

En ambos lotes usamos tres semillas, 1M de pasos por modelo y 200 laberintos nuevos
por evaluación, con la misma red entre condiciones, movimientos inválidos excluidos
y sin reward shaping. La escritura aprendida mejoró sobre no tener marcas en las
tres semillas, aunque menos que la automática.

Esto nos permite separar la utilidad de leer memoria espacial de la dificultad
de aprender a escribirla. Aporta una explicación candidata sobre la observación,
pero falta contrastar ese mecanismo directamente en MiniWorld. Como entregamos
mañana, proponemos cerrar acá los experimentos y concentrarnos en el informe.
¿Te parece suficiente con estos controles y límites explícitos, o falta alguna
prueba indispensable para responder tu devolución?

¡Gracias!
