from typing import Any, List, Optional, Tuple
from engine import CellularRule


# Directii cardinale in sensul acelor de ceasornic: 0=Nord, 1=Est, 2=Sud, 3=Vest
_DIRECTIONS: Tuple[Tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))


class LangtonsAntRule(CellularRule):
    def __init__(
        self,
        turn_rule: str = "RL",
        start_pos: Optional[Tuple[int, int]] = None,
        start_dir: int = 0,
    ):
        turn_rule = turn_rule.upper()
        if len(turn_rule) < 2 or any(ch not in ("L", "R") for ch in turn_rule):
            raise ValueError(
                f"turn_rule trebuie sa contina cel putin 2 caractere 'L'/'R', primit {turn_rule!r}"
            )

        self.turn_rule = turn_rule
        self.num_colors = len(turn_rule)
        self.ant_pos: Optional[Tuple[int, int]] = start_pos
        self.ant_dir: int = start_dir % 4

    @property
    def neighborhood_type(self) -> str:
        return "von_neumann"

    def apply(self, cell_state: Any, neighbors: List[Any]) -> Any:
        return cell_state

    def apply_grid(self, grid: Any) -> Any:
        next_grid = grid.clone()

        if self.ant_pos is None:
            self.ant_pos = (grid.height // 2, grid.width // 2)

        r, c = self.ant_pos

        if not (0 <= r < grid.height and 0 <= c < grid.width):
            return next_grid

        current_color = int(next_grid.get_cell(r, c)) % self.num_colors
        turn = self.turn_rule[current_color]

        if turn == "R":
            self.ant_dir = (self.ant_dir + 1) % 4
        else:
            self.ant_dir = (self.ant_dir - 1) % 4

        next_color = (current_color + 1) % self.num_colors
        next_grid.set_cell(r, c, next_color)

        dr, dc = _DIRECTIONS[self.ant_dir]
        nr, nc = r + dr, c + dc

        if grid.boundary == "toroidal":
            nr %= grid.height
            nc %= grid.width

        self.ant_pos = (nr, nc)
        return next_grid