from gymnasium.envs.registration import register

# Registro perezoso: MiniWorld (y su ventana OpenGL) se importa recién al crear
# MarkedMaze-v0, así la grilla funciona sin pantalla.
register(id="MarkedMaze-v0", entry_point="marcas.env:MarkedMaze")
register(id="MarkedGrid-v0", entry_point="marcas.grid_env:MarkedGrid")
