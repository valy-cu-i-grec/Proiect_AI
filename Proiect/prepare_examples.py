from pathlib import Path

import numpy as np
import json

from grid import neighborhood_offsets


DATASET_DIR = Path(__file__).resolve().parent / "dataset"


def extract_rule30_examples(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if frames.ndim != 3 or frames.shape[1] != 1 or frames.shape[0] < 2:
        raise ValueError("Expected at least two generations of a one-row grid.")

    current_rows = frames[:-1, 0, :]
    next_rows = frames[1:, 0, :]

    left_neighbors = np.roll(current_rows, shift=1, axis=1)
    right_neighbors = np.roll(current_rows, shift=-1, axis=1)

    neighborhoods = np.stack(
        [left_neighbors, current_rows, right_neighbors],
        axis=-1,
    )

    inputs = neighborhoods.reshape(-1, 3)
    targets = next_rows.reshape(-1)
    return inputs, targets

def extract_2d_examples(
    frames: np.ndarray,
    neighborhood: str,
    boundary_value: int,
) -> tuple[np.ndarray, np.ndarray]:
    if frames.ndim != 3 or frames.shape[0] < 2:
        raise ValueError("Expected at least two generations of a 2D grid.")

    current = frames[:-1]
    targets = frames[1:].reshape(-1)
    height, width = current.shape[1:]

    padded = np.pad(
        current,
        pad_width=((0, 0), (1, 1), (1, 1)),
        mode="constant",
        constant_values=boundary_value,
    )

    columns = [current]
    for row_offset, col_offset in neighborhood_offsets(neighborhood, radius=1):
        row_start = 1 + row_offset
        col_start = 1 + col_offset
        neighbor = padded[
            :,
            row_start : row_start + height,
            col_start : col_start + width,
        ]
        columns.append(neighbor)

    inputs = np.stack(columns, axis=-1).reshape(-1, len(columns))
    return inputs, targets

def check_2d_examples() -> None:
    train_dir = DATASET_DIR / "train"

    with np.load(train_dir / "forestfire" / "seed_0.npz") as data:
        state_map = json.loads(data["state_map_json"].item())
        inputs, targets = extract_2d_examples(
            data["frames"],
            neighborhood="moore",
            boundary_value=state_map["empty"],
        )

    center = inputs[:, 0]
    neighbors = inputs[:, 1:]
    burning = center == state_map["fire"]
    tree_near_fire = (
        (center == state_map["tree"])
        & np.any(neighbors == state_map["fire"], axis=1)
    )

    assert np.all(targets[burning] == state_map["empty"])
    assert np.all(targets[tree_near_fire] == state_map["fire"])

    print(f"Forest Fire: inputs {inputs.shape}, targets {targets.shape}")
    print(f"Checked {burning.sum()} burning cells and {tree_near_fire.sum()} exposed trees.")

    with np.load(train_dir / "sandpile" / "seed_0.npz") as data:
        config = json.loads(data["metadata_json"].item())["config"]
        threshold = config["rule_params"]["threshold"]
        inputs, targets = extract_2d_examples(
            data["frames"],
            neighborhood="von_neumann",
            boundary_value=config["fixed_value"],
        )

    center = inputs[:, 0]
    neighbors = inputs[:, 1:]
    expected = center % threshold + (neighbors // threshold).sum(axis=1)
    np.testing.assert_array_equal(targets, expected)

    print(f"Sandpile: inputs {inputs.shape}, targets {targets.shape}")
    print(f"All {len(targets)} examples match the Sandpile rule.")

def main() -> None:
    path = DATASET_DIR / "train" / "rule30" / "seed_0.npz"

    with np.load(path) as data:
        inputs, targets = extract_rule30_examples(data["frames"])

    print(f"Input shape:  {inputs.shape}")
    print(f"Target shape: {targets.shape}")

    for neighborhood, target in zip(inputs[:5], targets[:5]):
        print(f"{neighborhood.tolist()} -> {int(target)}")

    rule30_outputs = np.array([0, 1, 1, 1, 1, 0, 0, 0])
    left, center, right = inputs.T
    pattern_indices = 4 * left + 2 * center + right
    expected_targets = rule30_outputs[pattern_indices]

    np.testing.assert_array_equal(targets, expected_targets)
    print(f"All {len(targets)} examples match Rule 30.")
    check_2d_examples()


if __name__ == "__main__":
    main()