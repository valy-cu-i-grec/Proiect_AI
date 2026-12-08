import random
from collections import Counter
from typing import Any, List, Optional
from engine import CellularRule


class VoterRule(CellularRule):
    def __init__(
        self,
        mode: str = "majority",
        neighborhood: str = "moore",
        radius: int = 1,
        seed: Optional[int] = None,
    ):
        mode = mode.lower()
        if mode not in ("majority", "stochastic"):
            raise ValueError(f"mode necunoscut: {mode} (acceptate: 'majority', 'stochastic')")

        self.mode = mode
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
        vecini = list(neighbors)
        if not vecini:
            return cell_state

        if self.mode == "stochastic":
            return self._rng.choice(vecini)

        counts = Counter(vecini)
        top = counts.most_common(2)

        if len(top) == 1 or top[0][1] > top[1][1]:
            return top[0][0]

        return cell_state