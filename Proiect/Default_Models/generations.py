from typing import Iterable, List
from engine import CellularRule


class GenerationsRule(CellularRule):
    def __init__(
        self,
        birth: Iterable[int] = (2,),
        survive: Iterable[int] = (),
        num_states: int = 3,
        neighborhood: str = "moore",
        radius: int = 1,
    ):
        if num_states < 2:
            raise ValueError(f"num_states trebuie sa fie >= 2, primit {num_states}")
        self.birth = set(birth)
        self.survive = set(survive)
        self.num_states = num_states
        self._neighborhood = neighborhood
        self._radius = radius

    @property
    def neighborhood_type(self) -> str:
        return self._neighborhood

    @property
    def radius(self) -> int:
        return self._radius

    def apply(self, cell_state: int, neighbors: List[int]) -> int:
        active_neighbors = sum(1 for n in neighbors if int(n) == 1)

        if cell_state == 0:
            return 1 if active_neighbors in self.birth else 0

        if cell_state == 1:
            if active_neighbors in self.survive:
                return 1
            return 2 if self.num_states > 2 else 0

        next_state = cell_state + 1
        return next_state if next_state < self.num_states else 0