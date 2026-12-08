from typing import List, Optional
from engine import CellularRule


class DiffusionRule(CellularRule):
    def __init__(
        self,
        alpha: Optional[float] = None,
        neighborhood: str = "von_neumann",
        radius: int = 1,
    ):
        if alpha is not None and not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha trebuie sa fie intre 0.0 si 1.0, primit {alpha}")

        self.alpha = alpha
        self._neighborhood = neighborhood
        self._radius = radius

    @property
    def neighborhood_type(self) -> str:
        return self._neighborhood

    @property
    def radius(self) -> int:
        return self._radius

    def apply(self, cell_state: float, neighbors: List[float]) -> float:
        current = float(cell_state)
        vecini = [float(n) for n in neighbors]

        if not vecini:
            return current

        if self.alpha is None:
            return (current + sum(vecini)) / (len(vecini) + 1)

        avg_neighbors = sum(vecini) / len(vecini)
        return current + self.alpha * (avg_neighbors - current)