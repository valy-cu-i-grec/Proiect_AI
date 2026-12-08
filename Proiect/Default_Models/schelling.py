import random
from typing import Any, List, Optional, Tuple
from engine import CellularRule


class SchellingRule(CellularRule):
    def __init__(
        self,
        tolerance: float = 0.4,
        empty_state: Any = ".",
        neighborhood: str = "moore",
        radius: int = 1,
        seed: Optional[int] = None,
    ):
        if not (0.0 <= tolerance <= 1.0):
            raise ValueError(f"tolerance trebuie sa fie intre 0.0 si 1.0, primit {tolerance}")

        self.tolerance = tolerance
        self.empty_state = empty_state
        self._neighborhood = neighborhood
        self._radius = radius
        self._rng = random.Random(seed)

    @property
    def neighborhood_type(self) -> str:
        return self._neighborhood

    @property
    def radius(self) -> int:
        return self._radius

    def apply(self, cell_state: Any, neighbors: List[Any]) -> Any:
        return cell_state

    def apply_grid(self, grid: Any) -> Any:
        next_grid = grid.clone()

        empty_cells: List[Tuple[int, int]] = []
        unhappy_agents: List[Tuple[int, int, Any]] = []

        for r in range(grid.height):
            for c in range(grid.width):
                state = grid.get_cell(r, c)
                if state == self.empty_state:
                    empty_cells.append((r, c))
                    continue

                neighbors = grid.get_neighbors(
                    r, c, self._neighborhood, radius=self._radius
                )
                occupied = [n for n in neighbors if n != self.empty_state]

                if not occupied:
                    continue

                same_group = sum(1 for n in occupied if n == state)
                if (same_group / len(occupied)) < self.tolerance:
                    unhappy_agents.append((r, c, state))

        self._rng.shuffle(unhappy_agents)
        self._rng.shuffle(empty_cells)

        for r, c, state in unhappy_agents:
            if not empty_cells:
                break

            new_r, new_c = empty_cells.pop()
            next_grid.set_cell(new_r, new_c, state)
            next_grid.set_cell(r, c, self.empty_state)
            empty_cells.insert(0, (r, c))

        return next_grid