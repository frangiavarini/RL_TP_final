"""Control de A2: mantiene la marca actual constante, elimina historia visible."""
import numpy as np
from marcas.env import MarkedMaze


class CurrentCellReadout(MarkedMaze):
    def _visible_marks(self):
        visible = super()._visible_marks()
        current = np.zeros_like(visible)
        if hasattr(self, "agent"):
            cell = self.pos_to_cell(self.agent.pos)
            current[cell] = visible[cell]
        return current
