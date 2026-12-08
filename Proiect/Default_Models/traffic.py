import random
from typing import Any, List, Optional
from engine import CellularRule


class TrafficRule(CellularRule):
    # Familie generala pentru simularea traficului 1D (modelul Nagel-Schreckenberg).
    # Conventie stari in grila 1D:
    #   -1 = celula libera (drum gol)
    #    0 .. max_velocity = masina cu viteza curenta (0 = oprita, 1..5 = in miscare)
    #
    # Varianta simpla din specificatie este un caz particular direct:
    #   max_velocity=1, p_brake=0.0 (masina avanseaza 1 celula daca e liber in fata, altfel sta).

    def __init__(
        self,
        max_velocity: int = 5,
        p_brake: float = 0.2,
        seed: Optional[int] = None,
    ):
        if max_velocity < 1:
            raise ValueError(f"max_velocity trebuie sa fie >= 1, primit {max_velocity}")
        if not (0.0 <= p_brake <= 1.0):
            raise ValueError(f"p_brake trebuie sa fie intre 0.0 si 1.0, primit {p_brake}")

        self.max_velocity = max_velocity
        self.p_brake = p_brake
        self._rng = random.Random(seed)

    @property
    def neighborhood_type(self) -> str:
        return "1d"

    def apply(self, cell_state: Any, neighbors: List[Any]) -> Any:
        return cell_state

    def apply_grid(self, grid: Any) -> Any:
        width = grid.width
        next_grid = grid.clone()
        next_grid.init_empty(-1)

        for r in range(grid.height):
            for c in range(width):
                val = int(grid.get_cell(r, c))
                if val < 0:
                    continue  # celula goala

                v = min(val + 1, self.max_velocity)

                dist = 0
                for step in range(1, v + 1):
                    nc = c + step
                    if grid.boundary == "toroidal":
                        nc %= width
                    elif nc >= width:
                        break

                    if int(grid.get_cell(r, nc)) >= 0:
                        break
                    dist += 1

                if dist < v:
                    v = dist

                if v > 0 and self._rng.random() < self.p_brake:
                    v -= 1

                new_c = c + v
                if grid.boundary == "toroidal":
                    new_c %= width
                    next_grid.set_cell(r, new_c, v)
                elif new_c < width:
                    next_grid.set_cell(r, new_c, v)

        return next_grid