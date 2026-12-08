import random
from typing import Any, Dict, List, Optional, Tuple
from engine import CellularRule


class EcosystemRule(CellularRule):
    def __init__(
        self,
        use_grass: bool = False,
        p_grass_growth: float = 0.08,
        rabbit_init_energy: int = 6,
        rabbit_food_value: int = 4,
        rabbit_reproduce_turns: int = 3,
        rabbit_reproduce_energy: int = 10,
        fox_init_energy: int = 8,
        fox_food_value: int = 6,
        fox_reproduce_energy: int = 14,
        neighborhood: str = "moore",
        seed: Optional[int] = None,
    ):
        self.use_grass = use_grass
        self.p_grass_growth = p_grass_growth

        self.rabbit_init_energy = rabbit_init_energy
        self.rabbit_food_value = rabbit_food_value
        self.rabbit_reproduce_turns = rabbit_reproduce_turns
        self.rabbit_reproduce_energy = rabbit_reproduce_energy

        self.fox_init_energy = fox_init_energy
        self.fox_food_value = fox_food_value
        self.fox_reproduce_energy = fox_reproduce_energy

        self._neighborhood = neighborhood
        self._rng = random.Random(seed)

        self._energy: Dict[Tuple[int, int], int] = {}
        self._age: Dict[Tuple[int, int], int] = {}
        self._initialized: bool = False

    @property
    def neighborhood_type(self) -> str:
        return self._neighborhood

    def apply(self, cell_state: Any, neighbors: List[Any]) -> Any:
        return cell_state

    def _get_neighbor_coords(self, grid: Any, r: int, c: int) -> List[Tuple[int, int]]:
        offsets = (
            [(-1, 0), (1, 0), (0, -1), (0, 1)]
            if self._neighborhood == "von_neumann"
            else [
                (-1, -1), (-1, 0), (-1, 1),
                (0, -1),           (0, 1),
                (1, -1),  (1, 0),  (1, 1),
            ]
        )
        coords: List[Tuple[int, int]] = []
        for dr, dc in offsets:
            nr, nc = r + dr, c + dc
            if grid.boundary == "toroidal":
                coords.append((nr % grid.height, nc % grid.width))
            elif 0 <= nr < grid.height and 0 <= nc < grid.width:
                coords.append((nr, nc))
        return coords

    def _init_internal_state(self, grid: Any) -> None:
        self._energy.clear()
        self._age.clear()
        for r in range(grid.height):
            for c in range(grid.width):
                val = grid.get_cell(r, c)
                if val == "RABBIT":
                    self._energy[(r, c)] = self.rabbit_init_energy
                    self._age[(r, c)] = 0
                elif val == "FOX":
                    self._energy[(r, c)] = self.fox_init_energy
        self._initialized = True

    def _find_random_cell(self, grid: Any, target_state: str) -> Optional[Tuple[int, int]]:
        candidates = [
            (r, c)
            for r in range(grid.height)
            for c in range(grid.width)
            if grid.get_cell(r, c) == target_state
        ]
        return self._rng.choice(candidates) if candidates else None

    def apply_grid(self, grid: Any) -> Any:
        if not self._initialized:
            self._init_internal_state(grid)

        next_grid = grid.clone()

        if self.use_grass:
            for r in range(next_grid.height):
                for c in range(next_grid.width):
                    if next_grid.get_cell(r, c) == "EMPTY":
                        if self._rng.random() < self.p_grass_growth:
                            next_grid.set_cell(r, c, "GRASS")

        rabbits = [
            (r, c)
            for r in range(next_grid.height)
            for c in range(next_grid.width)
            if next_grid.get_cell(r, c) == "RABBIT"
        ]
        foxes = [
            (r, c)
            for r in range(next_grid.height)
            for c in range(next_grid.width)
            if next_grid.get_cell(r, c) == "FOX"
        ]
        self._rng.shuffle(rabbits)
        self._rng.shuffle(foxes)

        for pos in rabbits:
            r, c = pos
            if next_grid.get_cell(r, c) != "RABBIT":
                continue

            neighbors = self._get_neighbor_coords(next_grid, r, c)

            if not self.use_grass:
                age = self._age.pop(pos, 0) + 1
                empty_nbs = [p for p in neighbors if next_grid.get_cell(p[0], p[1]) == "EMPTY"]

                if empty_nbs:
                    new_pos = self._rng.choice(empty_nbs)
                    next_grid.set_cell(new_pos[0], new_pos[1], "RABBIT")
                    if age >= self.rabbit_reproduce_turns:
                        # Lasa un pui in celula veche
                        next_grid.set_cell(r, c, "RABBIT")
                        self._age[pos] = 0
                        self._age[new_pos] = 0
                    else:
                        next_grid.set_cell(r, c, "EMPTY")
                        self._age[new_pos] = age
                else:
                    self._age[pos] = age
            else:
                energy = self._energy.pop(pos, self.rabbit_init_energy) - 1
                if energy <= 0:
                    next_grid.set_cell(r, c, "EMPTY")
                    continue

                grass_nbs = [p for p in neighbors if next_grid.get_cell(p[0], p[1]) == "GRASS"]
                empty_nbs = [p for p in neighbors if next_grid.get_cell(p[0], p[1]) == "EMPTY"]

                new_pos = pos
                if grass_nbs:
                    new_pos = self._rng.choice(grass_nbs)
                    energy += self.rabbit_food_value
                elif empty_nbs:
                    new_pos = self._rng.choice(empty_nbs)

                if new_pos != pos:
                    next_grid.set_cell(new_pos[0], new_pos[1], "RABBIT")
                    next_grid.set_cell(r, c, "EMPTY")

                if energy >= self.rabbit_reproduce_energy:
                    spawn_pos = self._find_random_cell(next_grid, "GRASS")
                    if spawn_pos is not None:
                        energy //= 2
                        next_grid.set_cell(spawn_pos[0], spawn_pos[1], "RABBIT")
                        self._energy[spawn_pos] = energy

                self._energy[new_pos] = energy

        for pos in foxes:
            r, c = pos
            if next_grid.get_cell(r, c) != "FOX":
                continue

            energy = self._energy.pop(pos, self.fox_init_energy) - 1
            neighbors = self._get_neighbor_coords(next_grid, r, c)

            rabbit_nbs = [p for p in neighbors if next_grid.get_cell(p[0], p[1]) == "RABBIT"]
            walkable_states = ("EMPTY", "GRASS") if self.use_grass else ("EMPTY",)
            walkable_nbs = [
                p for p in neighbors if next_grid.get_cell(p[0], p[1]) in walkable_states
            ]

            new_pos = pos
            if rabbit_nbs:
                new_pos = self._rng.choice(rabbit_nbs)
                self._energy.pop(new_pos, None)
                self._age.pop(new_pos, None)
                energy += self.fox_food_value
            elif walkable_nbs:
                new_pos = self._rng.choice(walkable_nbs)

            if energy <= 0:
                next_grid.set_cell(r, c, "EMPTY")
                continue

            if new_pos != pos:
                next_grid.set_cell(new_pos[0], new_pos[1], "FOX")
                next_grid.set_cell(r, c, "EMPTY")

            if self.use_grass and energy >= self.fox_reproduce_energy:
                spawn_pos = self._find_random_cell(next_grid, "GRASS")
                if spawn_pos is not None:
                    energy //= 2
                    next_grid.set_cell(spawn_pos[0], spawn_pos[1], "FOX")
                    self._energy[spawn_pos] = energy

            self._energy[new_pos] = energy

        return next_grid