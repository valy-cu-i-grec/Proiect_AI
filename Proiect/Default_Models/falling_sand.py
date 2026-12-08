import random
from typing import Any, List, Optional, Set, Tuple
from engine import CellularRule


class FallingSandRule(CellularRule):
    def __init__(
        self,
        empty_state: Any = "EMPTY",
        sand_state: Any = "SAND",
        rock_state: Any = "ROCK",
        water_state: Any = "WATER",
        seed: Optional[int] = None,
    ):
        self.empty = empty_state
        self.sand = sand_state
        self.rock = rock_state
        self.water = water_state
        self._rng = random.Random(seed)

    @property
    def neighborhood_type(self) -> str:
        return "moore"

    def apply(self, cell_state: Any, neighbors: List[Any]) -> Any:
        return cell_state

    def apply_grid(self, grid: Any) -> Any:
        next_grid = grid.clone()
        height, width = grid.height, grid.width

        moved: Set[Tuple[int, int]] = set()

        for r in range(height - 1, -1, -1):
            cols = list(range(width))
            self._rng.shuffle(cols)

            for c in cols:
                if (r, c) in moved:
                    continue

                state = next_grid.get_cell(r, c)
                if state == self.empty or state == self.rock:
                    continue

                side_dirs = [-1, 1]
                self._rng.shuffle(side_dirs)

                if state == self.sand:
                    self._update_sand(next_grid, r, c, height, width, side_dirs, moved)
                elif state == self.water:
                    self._update_water(next_grid, r, c, height, width, side_dirs, moved)

        return next_grid

    def _update_sand(
        self,
        grid: Any,
        r: int,
        c: int,
        height: int,
        width: int,
        side_dirs: List[int],
        moved: Set[Tuple[int, int]],
    ) -> None:
        if r + 1 >= height:
            return

        below = grid.get_cell(r + 1, c)
        if below == self.empty or below == self.water:
            grid.set_cell(r + 1, c, self.sand)
            grid.set_cell(r, c, below)
            moved.add((r + 1, c))
            if below == self.water:
                moved.add((r, c))
            return

        for dc in side_dirs:
            nc = c + dc
            if 0 <= nc < width:
                diag = grid.get_cell(r + 1, nc)
                if diag == self.empty or diag == self.water:
                    grid.set_cell(r + 1, nc, self.sand)
                    grid.set_cell(r, c, diag)
                    moved.add((r + 1, nc))
                    if diag == self.water:
                        moved.add((r, c))
                    return

    def _update_water(
        self,
        grid: Any,
        r: int,
        c: int,
        height: int,
        width: int,
        side_dirs: List[int],
        moved: Set[Tuple[int, int]],
    ) -> None:
        if r + 1 < height and grid.get_cell(r + 1, c) == self.empty:
            grid.set_cell(r + 1, c, self.water)
            grid.set_cell(r, c, self.empty)
            moved.add((r + 1, c))
            return

        if r + 1 < height:
            for dc in side_dirs:
                nc = c + dc
                if 0 <= nc < width and grid.get_cell(r + 1, nc) == self.empty:
                    grid.set_cell(r + 1, nc, self.water)
                    grid.set_cell(r, c, self.empty)
                    moved.add((r + 1, nc))
                    return

        for dc in side_dirs:
            nc = c + dc
            if 0 <= nc < width and grid.get_cell(r, nc) == self.empty:
                grid.set_cell(r, nc, self.water)
                grid.set_cell(r, c, self.empty)
                moved.add((r, nc))
                return