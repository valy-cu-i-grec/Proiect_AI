import random
from typing import List, Optional
from engine import CellularRule


class ForestFireRule(CellularRule):

    def __init__(
        self,
        p_growth: float = 0.05,
        p_ignite: float = 0.0001,
        neighborhood: str = "moore",
        radius: int = 1,
        seed: Optional[int] = None,
    ):
        self.p_growth = p_growth
        self.p_ignite = p_ignite
        self._neighborhood = neighborhood
        self._radius = radius
        self._rng = random.Random(seed)

    @property
    def neighborhood_type(self) -> str:
        return self._neighborhood

    @property
    def radius(self) -> int:
        return self._radius

    def apply(self, cell_state: str, neighbors: List[str]) -> str:
        if cell_state == "fire":
            return "empty"

        if cell_state == "empty":
            if self._rng.random() < self.p_growth:
                return "tree"
            return "empty"

        if cell_state == "tree":
            if "fire" in list(neighbors) or self._rng.random() < self.p_ignite:
                return "fire"
            return "tree"

        return cell_state