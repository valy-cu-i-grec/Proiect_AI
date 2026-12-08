import random
from typing import Any, List, Optional
import numpy as np
from engine import CellularRule


class EpidemicRule(CellularRule):
    # Familie generala pentru simularea epidemiilor (modelul SIR: S, I, R).
    # Moduri suportate:
    #   - "deterministic": S -> I daca are cel putin 'infection_threshold' vecini I.
    #   - "probabilistic": S -> I cu probabilitatea 'p_infect' pentru fiecare vecin I.
    # Recuperarea: I -> R dupa 'recovery_turns' pasi.

    def __init__(
        self,
        mode: str = "probabilistic",
        p_infect: float = 0.3,
        infection_threshold: int = 2,
        recovery_turns: int = 3,
        neighborhood: str = "moore",
        radius: int = 1,
        seed: Optional[int] = None,
    ):
        mode = mode.lower()
        if mode not in ("deterministic", "probabilistic"):
            raise ValueError(
                f"mode necunoscut: {mode} (acceptate: 'deterministic', 'probabilistic')"
            )
        if recovery_turns < 1:
            raise ValueError(f"recovery_turns trebuie sa fie >= 1, primit {recovery_turns}")

        self.mode = mode
        self.p_infect = p_infect
        self.infection_threshold = infection_threshold
        self.recovery_turns = recovery_turns
        self._neighborhood = neighborhood
        self._radius = radius
        self._rng = random.Random(seed)

        self._timers: Optional[np.ndarray] = None

    @property
    def neighborhood_type(self) -> str:
        return self._neighborhood

    @property
    def radius(self) -> int:
        return self._radius

    def _should_infect(self, infected_neighbors: int) -> bool:
        if infected_neighbors <= 0:
            return False

        if self.mode == "deterministic":
            return infected_neighbors >= self.infection_threshold


        prob_no_infection = (1.0 - self.p_infect) ** infected_neighbors
        return self._rng.random() < (1.0 - prob_no_infection)

    def apply(self, cell_state: str, neighbors: List[str]) -> str:
        if cell_state == "R":
            return "R"
        if cell_state == "I":
            return "R"
        if cell_state == "S":
            infected_count = sum(1 for n in neighbors if n == "I")
            return "I" if self._should_infect(infected_count) else "S"
        return cell_state

    def apply_grid(self, grid: Any) -> Any:
        if self._timers is None or self._timers.shape != grid.shape:
            self._timers = np.zeros(grid.shape, dtype=int)
            for r in range(grid.height):
                for c in range(grid.width):
                    if grid.get_cell(r, c) == "I":
                        self._timers[r, c] = 1

        next_grid = grid.clone()
        next_timers = np.zeros(grid.shape, dtype=int)

        for r in range(grid.height):
            for c in range(grid.width):
                state = grid.get_cell(r, c)

                if state == "R":
                    next_grid.set_cell(r, c, "R")

                elif state == "I":
                    if self._timers[r, c] >= self.recovery_turns:
                        next_grid.set_cell(r, c, "R")
                        next_timers[r, c] = 0
                    else:
                        next_grid.set_cell(r, c, "I")
                        next_timers[r, c] = self._timers[r, c] + 1

                elif state == "S":
                    neighbors = grid.get_neighbors(
                        r, c, self._neighborhood, radius=self._radius
                    )
                    infected_count = sum(1 for n in neighbors if n == "I")
                    if self._should_infect(infected_count):
                        next_grid.set_cell(r, c, "I")
                        next_timers[r, c] = 1
                    else:
                        next_grid.set_cell(r, c, "S")

        self._timers = next_timers
        return next_grid