from typing import List
from engine import CellularRule


class Elementary1DRule(CellularRule):

    def __init__(self, rule_number: int = 30):
        if not (0 <= rule_number <= 255):
            raise ValueError(f"rule_number trebuie sa fie intre 0 si 255, primit {rule_number}")
        self.rule_number = rule_number

        self._table = {}
        for i in range(8):
            pattern = ((i >> 2) & 1, (i >> 1) & 1, i & 1)
            self._table[pattern] = (rule_number >> i) & 1

    @property
    def neighborhood_type(self) -> str:
        return "1d"

    def apply(self, cell_state: int, neighbors: List[int]) -> int:
        pattern = (int(neighbors[0]), int(cell_state), int(neighbors[1]))
        return self._table[pattern]