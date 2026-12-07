"""Genera un esquema de la observación de MarkedGrid-v0 (semilla 7)."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from marcas.grid_env import MarkedGrid


def main():
    env = MarkedGrid(mark_mode="learned")
    env.reset(seed=7)
    # Trayectoria de ejemplo: norte, este y sur, dejando una marca al salir.
    for move in (0, 1, 2):
        obs, _, _, _, _ = env.step([move, 1])

    row, col = env.current_cell()
    marks = obs["marks"][:10].reshape(5, 2).argmax(axis=1)
    passages = obs["marks"][10:].astype(bool)
    fig, (maze, local) = plt.subplots(
        1, 2, figsize=(9.2, 4.4), gridspec_kw={"width_ratios": [1, 1.25]},
        layout="constrained",
    )

    maze.set_title("Laberinto completo", loc="left", fontweight="bold")
    maze.set(xlim=(-0.1, 9.1), ylim=(9.1, -0.1), aspect="equal")
    maze.axis("off")
    for r in range(9):
        for c in range(9):
            maze.add_patch(Rectangle((c, r), 1, 1, facecolor="white",
                                     edgecolor="#d4dce5", linewidth=0.55))
            if env.marks[r, c]:
                maze.scatter(c + 0.5, r + 0.5, s=76, marker="s",
                             color="#d39017", zorder=3)
            if not env.accessible((r, c), (r + 1, c)):
                maze.plot([c, c + 1], [r + 1, r + 1], color="#253449", lw=1.8)
            if not env.accessible((r, c), (r, c + 1)):
                maze.plot([c + 1, c + 1], [r, r + 1], color="#253449", lw=1.8)
    maze.plot([0, 9, 9], [0, 0, 9], color="#253449", lw=1.8)
    maze.plot([0, 0], [0, 9], color="#253449", lw=1.8)
    goal_row, goal_col = env.goal_cell
    maze.scatter(col + 0.5, row + 0.5, s=100, color="#2367a4", label="Agente", zorder=4)
    maze.scatter(goal_col + 0.5, goal_row + 0.5, s=155, marker="*", color="#ad3b45",
                 label="Objetivo", zorder=4)
    maze.scatter([], [], s=55, marker="s", color="#d39017", label="Marca")
    maze.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3,
                frameon=False, fontsize=9)

    local.set_title("Observación del agente", loc="left", fontweight="bold")
    local.axis("off")
    local.text(0.03, 0.90, f"Fila {row}, columna {col}", fontsize=12,
               transform=local.transAxes)
    directions = ("Actual", "Norte", "Este", "Sur", "Oeste")
    movement = ["—", *("Libre" if open_ else "Pared" for open_ in passages)]
    table = local.table(
        cellText=list(zip(directions, marks, movement)),
        colLabels=["Celda", "Marca", "Paso desde aquí"],
        bbox=(0.03, 0.22, 0.94, 0.60), cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#e4ebf4" if r == 0 else "#f3f6fa")
        if r == 0:
            cell.set_text_props(weight="bold")
        elif c == 1 and marks[r - 1]:
            cell.set_facecolor("#f8dfaf")
    local.text(0.03, 0.12, "0 = sin marca   ·   1 = marcada",
               transform=local.transAxes, fontsize=10, color="#495a70")
    output = Path(__file__).resolve().parents[1] / "figs" / "grilla_observacion.png"
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    env.close()


if __name__ == "__main__":
    main()
