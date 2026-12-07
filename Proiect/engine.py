from abc import ABC, abstractmethod
from typing import Any, Generator, List, Optional


class CellularRule(ABC):
    # Clasa de baza abstracta pentru orice regula de automat celular

    @property
    @abstractmethod
    def neighborhood_type(self) -> str:
        # Returneaza tipul de vecinatate ('moore', 'von_neumann', '1d')
        pass

    @property
    def radius(self) -> int:
        # Raza implicita a vecinatatii; poate fi suprascrisa de reguli mai complexe
        return 1

    @abstractmethod
    def apply(self, cell_state: Any, neighbors: List[Any]) -> Any:
        # Aplica regula locala pentru o singura celula
        pass

    def apply_grid(self, grid: Any) -> Optional[Any]:
        # Metoda optionala pentru actualizare vectorizata (rapida) a intregii grile.
        # Daca returneaza None, motorul foloseste bucla standard celula cu celula.
        return None


class AutomatonEngine:
    # Motorul agnostic care executa tranzitiile generatiilor

    def __init__(self, initial_grid: Any, rule: CellularRule):
        self.current_grid = initial_grid
        self.rule = rule

    def step(self) -> Any:
        # 1. Incercam mai intai calea rapida (vectorizata), daca regula o implementeaza
        fast_next = self.rule.apply_grid(self.current_grid)
        if fast_next is not None:
            self.current_grid = fast_next
            return self.current_grid

        # 2. Altfel, folosim calea standard cu double buffering (celula cu celula)
        next_grid = self.current_grid.clone()

        for r in range(self.current_grid.height):
            for c in range(self.current_grid.width):
                current_val = self.current_grid.get_cell(r, c)
                neighbors = self.current_grid.get_neighbors(
                    r, c, self.rule.neighborhood_type, radius=self.rule.radius
                )

                new_val = self.rule.apply(current_val, neighbors)
                next_grid.set_cell(r, c, new_val)

        self.current_grid = next_grid
        return self.current_grid

    def run(self, steps: int) -> Generator[Any, None, None]:
        # Generator care livreaza starea initiala si apoi fiecare generatie calculata
        yield self.current_grid

        for _ in range(steps):
            yield self.step()