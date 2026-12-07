import json

import numpy as np

from grid import neighborhood_offsets
from prepare_examples import DATASET_DIR, extract_2d_examples, extract_rule30_examples


AUTOMATA = ("rule30", "forestfire", "sandpile")


def spatial_columns(neighborhood: str) -> list[int]:
    offsets = [(0, 0), *neighborhood_offsets(neighborhood, radius=1)]
    return [(row + 1) * 3 + (col + 1) for row, col in offsets]


def load_split(split_name: str) -> tuple[np.ndarray, np.ndarray]:
    input_batches = []
    target_batches = []

    for automaton_id, name in enumerate(AUTOMATA):
        folder = DATASET_DIR / split_name / name
        paths = sorted(folder.glob("seed_*.npz"))

        if not paths:
            raise FileNotFoundError(f"No simulations found in {folder}")

        for path in paths:
            with np.load(path) as data:
                frames = data["frames"]

                if name == "rule30":
                    local_inputs, targets = extract_rule30_examples(frames)
                    positions = [3, 4, 5]

                elif name == "forestfire":
                    state_map = json.loads(data["state_map_json"].item())
                    local_inputs, targets = extract_2d_examples(
                        frames, "moore", state_map["empty"]
                    )
                    positions = spatial_columns("moore")

                else:
                    config = json.loads(data["metadata_json"].item())["config"]
                    local_inputs, targets = extract_2d_examples(
                        frames, "von_neumann", config["fixed_value"]
                    )
                    positions = spatial_columns("von_neumann")

            inputs = np.zeros((len(targets), 12), dtype=np.float32)
            inputs[:, automaton_id] = 1
            inputs[:, [3 + position for position in positions]] = local_inputs

            input_batches.append(inputs)
            target_batches.append(targets)

    return np.concatenate(input_batches), np.concatenate(target_batches)


def main() -> None:
    for split_name in ("train", "validation"):
        inputs, targets = load_split(split_name)
        print(f"{split_name}: inputs {inputs.shape}, targets {targets.shape}")

        counts = inputs[:, :3].sum(axis=0).astype(int)
        for name, count in zip(AUTOMATA, counts):
            print(f"  {name}: {count} examples")


if __name__ == "__main__":
    main()