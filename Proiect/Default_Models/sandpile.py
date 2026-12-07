from typing import List
from engine import CellularRule


class SandpileRule(CellularRule):

    def __init__(
        self,
        threshold: int = 4,
        neighborhood: str = "von_neumann",
        radius: int = 1,
    ):
        if threshold < 1:
            raise ValueError(f"threshold trebuie sa fie >= 1, primit {threshold}")
        self.threshold = threshold
        self._neighborhood = neighborhood
        self._radius = radius

    @property
    def neighborhood_type(self) -> str:
        return self._neighborhood

    @property
    def radius(self) -> int:
        return self._radius

    def apply(self, cell_state: int, neighbors: List[int]) -> int:
        remains = cell_state % self.threshold
        received = sum(int(n) // self.threshold for n in neighbors)
        return remains + received