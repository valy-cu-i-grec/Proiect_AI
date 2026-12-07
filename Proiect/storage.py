from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from grid import Grid


class SimulationHistory:

    def __init__(self, metadata: Optional[Dict[str, Any]] = None) -> None:
        self._history: List[Grid] = []
        self.metadata: Dict[str, Any] = metadata or {}

    def record(self, grid: Grid) -> None:
        if not isinstance(grid, Grid):
            raise TypeError(f"Se astepta o instanta de Grid, primit {type(grid).__name__}")
        self._history.append(grid.clone())

    def get_generation(self, step: int) -> Grid:
        if not self._history:
            raise IndexError("Istoricul este gol. Nu exista nicio generatie salvata.")
        if step < -len(self._history) or step >= len(self._history):
            raise IndexError(f"Pasul {step} este in afara limitelor (0..{len(self._history) - 1}).")
        return self._history[step].clone()

    def latest(self) -> Grid:
        return self.get_generation(-1)

    def initial(self) -> Grid:
        return self.get_generation(0)

    @property
    def total_steps(self) -> int:
        return len(self._history)

    def clear(self) -> None:
        self._history.clear()

    def __len__(self) -> int:
        return self.total_steps

    def __iter__(self):
        for g in self._history:
            yield g.clone()

    def save_to_json(self, filepath: Union[str, Path]) -> None:
        if not self._history:
            raise ValueError("Nu se poate salva un istoric gol.")

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        first_grid = self._history[0]
        frames_data = [g.matrix.tolist() for g in self._history]

        payload = {
            "metadata": self.metadata,
            "config": {
                "height": first_grid.height,
                "width": first_grid.width,
                "boundary": first_grid.boundary,
                "fixed_value": first_grid.fixed_value,
                "states": list(first_grid.states) if first_grid.states else None,
            },
            "total_steps": len(self._history),
            "frames": frames_data,
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load_from_json(cls, filepath: Union[str, Path]) -> SimulationHistory:
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Fisierul nu a fost gasit la calea: {filepath}")

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        history_instance = cls(metadata=data.get("metadata", {}))
        config = data.get("config", {})
        boundary = config.get("boundary", "fixed")
        fixed_value = config.get("fixed_value", None)
        states = config.get("states")

        for frame in data.get("frames", []):
            restored_grid = Grid.from_matrix(
                matrix=frame,
                boundary=boundary,
                fixed_value=fixed_value,
                states=states,
            )
            history_instance._history.append(restored_grid)

        return history_instance

    def to_numpy(self) -> Tuple[np.ndarray, Dict[Any, int]]:
        if not self._history:
            raise ValueError("Nu se poate converti un istoric gol.")

        first_grid = self._history[0]
        state_to_idx: Dict[Any, int] = {}

        if first_grid.dtype.kind in ("O", "U", "S"):
            if first_grid.states is not None:
                vocab = list(first_grid.states)
            else:
                unique_states = set()
                for g in self._history:
                    unique_states.update(g.readonly_view().ravel().tolist())
                vocab = sorted(unique_states, key=str)

            state_to_idx = {state: idx for idx, state in enumerate(vocab)}

            mapped_frames = []
            for g in self._history:
                raw = g.readonly_view()
                numeric = np.empty(raw.shape, dtype=np.int32)
                for state, idx in state_to_idx.items():
                    numeric[raw == state] = idx
                mapped_frames.append(numeric)

            tensor = np.stack(mapped_frames, axis=0)
            return tensor, state_to_idx

        tensor = np.stack([g.readonly_view() for g in self._history], axis=0)
        return tensor, state_to_idx

    def save_to_npz(
        self,
        filepath: Union[str, Path],
        feature_vector: Optional[List[float]] = None,
    ) -> None:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        tensor, state_to_idx = self.to_numpy()

        payload: Dict[str, Any] = {
            "frames": tensor,
            "metadata_json": np.array(json.dumps(self.metadata)),
            "state_map_json": np.array(json.dumps({str(k): v for k, v in state_to_idx.items()})),
        }

        if feature_vector is not None:
            payload["features"] = np.asarray(feature_vector, dtype=np.float32)

        np.savez_compressed(filepath, **payload)


    def count_state_at_step(self, step: int, state: Any) -> int:
        grid = self.get_generation(step)
        return int(np.count_nonzero(grid.readonly_view() == state))

    def get_state_distribution(self, step: int) -> Dict[Any, int]:
        grid = self.get_generation(step)
        unique_vals, counts = np.unique(grid.readonly_view(), return_counts=True)
        return {val: int(cnt) for val, cnt in zip(unique_vals, counts)}

    def get_state_trajectory(self, state: Any) -> List[int]:
        trajectory: List[int] = []
        for g in self._history:
            cnt = int(np.count_nonzero(g.readonly_view() == state))
            trajectory.append(cnt)
        return trajectory

    def find_stability_step(self) -> Optional[int]:
        if len(self._history) < 2:
            return None
        for t in range(1, len(self._history)):
            if self._history[t] == self._history[t - 1]:
                return t
        return None

    def is_stable(self) -> bool:
        if len(self._history) < 2:
            return False
        return self._history[-1] == self._history[-2]

    def find_cycle(self, max_period: int = 15) -> Optional[Tuple[int, int]]:
        total = len(self._history)
        if total < 2:
            return None

        last_grid = self._history[-1]
        for period in range(1, min(max_period + 1, total)):
            candidate_step = total - 1 - period
            if last_grid == self._history[candidate_step]:
                return (candidate_step, period)

        return None