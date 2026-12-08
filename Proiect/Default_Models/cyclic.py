from typing import List
from engine import CellularRule


class CyclicRule(CellularRule):
    def __init__(
        self,
        num_states: int = 4,
        threshold: int = 2,
        neighborhood: str = "moore",
        radius: int = 1,
    ):
        if num_states < 2:
            raise ValueError(f"num_states trebuie sa fie >= 2, primit {num_states}")
        if threshold < 1:
            raise ValueError(f"threshold trebuie sa fie >= 1, primit {threshold}")

        self.num_states = num_states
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
        current = int(cell_state)
        next_state = (current + 1) % self.num_states

        count = sum(1 for n in neighbors if int(n) == next_state)

        if count >= self.threshold:
            return next_state
        return current