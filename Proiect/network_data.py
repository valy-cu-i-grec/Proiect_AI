import json

import numpy as np

from Default_models_run import get_all_experiments
from generate_dataset import DATASET_DIR
from grid import neighborhood_offsets


AUTOMATA = tuple(
    config.name.lower() for config, _ in get_all_experiments()
)

OFFSETS = [
    (row, col)
    for row in (-1, 0, 1)
    for col in (-1, 0, 1)
]
OFFSETS.extend((0, col) for col in (-5, -4, -3, -2, 2, 3, 4, 5))

OFFSET_COLUMNS = {
    offset: len(AUTOMATA) + index
    for index, offset in enumerate(OFFSETS)
}

INPUT_SIZE = len(AUTOMATA) + len(OFFSETS)


def active_offsets(config):
    if config["rule_family"] == "traffic":
        speed = config["rule_params"]["max_velocity"]
        return [(0, col) for col in range(-speed, speed + 1)]

    neighbors = neighborhood_offsets(config["neighborhood"], config["radius"])
    return [(0, 0), *neighbors]


def encode_grids(grids, config, state_map):
    steps, height, width = grids.shape
    name = config["name"].lower()

    inputs = np.zeros((steps, height, width, INPUT_SIZE), dtype=np.float32)
    inputs[..., AUTOMATA.index(name)] = 1

    offsets = active_offsets(config)
    radius = max(max(abs(row), abs(col)) for row, col in offsets)
    padding = ((0, 0), (radius, radius), (radius, radius))

    if config["boundary"] == "toroidal":
        padded = np.pad(grids, padding, mode="wrap")
    elif config["boundary"] == "fixed":
        value = config["fixed_value"]
        if state_map:
            value = state_map[str(value)]
        padded = np.pad(grids, padding, mode="constant", constant_values=value)
    else:
        raise ValueError(f"Unknown boundary: {config['boundary']}")

    for row, col in offsets:
        start_row = radius + row
        start_col = radius + col
        inputs[..., OFFSET_COLUMNS[(row, col)]] = padded[
            :,
            start_row : start_row + height,
            start_col : start_col + width,
        ]

    return inputs.reshape(-1, INPUT_SIZE)


def load_simulation(path):
    with np.load(path) as data:
        frames = data["frames"]
        config = json.loads(data["metadata_json"].item())["config"]
        state_map = json.loads(data["state_map_json"].item())

    inputs = encode_grids(frames[:-1], config, state_map)
    targets = frames[1:].reshape(-1)
    return inputs, targets


def main():
    for name in AUTOMATA:
        path = DATASET_DIR / "train" / name / "seed_0.npz"
        inputs, targets = load_simulation(path)

        with np.load(path) as data:
            frames = data["frames"]

        np.testing.assert_array_equal(
            inputs[:, OFFSET_COLUMNS[(0, 0)]],
            frames[:-1].reshape(-1).astype(np.float32),
        )
        np.testing.assert_array_equal(targets, frames[1:].reshape(-1))
        assert inputs.shape == (targets.size, INPUT_SIZE)

        if name == "01_rule30":
            left_of_first_cell = inputs[0, OFFSET_COLUMNS[(0, -1)]]
            assert left_of_first_cell == frames[0, 0, -1]

        if name == "07_traffic":
            five_cells_behind = inputs[0, OFFSET_COLUMNS[(0, -5)]]
            assert five_cells_behind == frames[0, 0, -5]

        if name == "13_diffusion":
            assert np.issubdtype(targets.dtype, np.floating)
            assert np.any(targets != np.floor(targets))

        print(f"{name:24} inputs={inputs.shape}  targets={targets.dtype}")


if __name__ == "__main__":
    main()