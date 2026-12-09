import csv
import json
from pathlib import Path

import joblib
import numpy as np

from build_training_data import AUTOMATA, spatial_columns
from prepare_examples import DATASET_DIR, extract_2d_examples, extract_rule30_examples


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "cellular_mlp.joblib"
RESULTS_PATH = PROJECT_DIR / "results" / "test_metrics.csv"
ROLLOUT_STEPS = 10


def predict_next_grid(model, name, grid, boundary_value):
    frames = np.stack((grid, grid))

    if name == "rule30":
        local_inputs, _ = extract_rule30_examples(frames)
        positions = [3, 4, 5]
    elif name == "forestfire":
        local_inputs, _ = extract_2d_examples(frames, "moore", boundary_value)
        positions = spatial_columns("moore")
    elif name == "sandpile":
        local_inputs, _ = extract_2d_examples(frames, "von_neumann", boundary_value)
        positions = spatial_columns("von_neumann")
    else:
        raise ValueError(f"Unknown automaton: {name}")

    inputs = np.zeros((grid.size, 12), dtype=np.float32)
    inputs[:, AUTOMATA.index(name)] = 1
    inputs[:, [3 + position for position in positions]] = local_inputs

    return model.predict(inputs).reshape(grid.shape)


def evaluate_automaton(model, name):
    paths = sorted((DATASET_DIR / "test" / name).glob("seed_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No test simulations found for {name}")

    one_step_correct = 0
    persistence_correct = 0
    total_cells = 0
    changed_correct = 0
    changed_cells = 0

    rollout_correct = 0
    rollout_persistence_correct = 0
    rollout_cells = 0
    exact_final_grids = 0

    for path in paths:
        with np.load(path) as data:
            frames = data["frames"]
            if name == "forestfire":
                boundary_value = json.loads(data["state_map_json"].item())["empty"]
            else:
                boundary_value = 0

        if len(frames) <= ROLLOUT_STEPS:
            raise ValueError(f"Too few generations for a 10-step rollout: {path}")

        for current, target in zip(frames[:-1], frames[1:]):
            prediction = predict_next_grid(model, name, current, boundary_value)
            correct = prediction == target
            changed = current != target

            one_step_correct += np.count_nonzero(correct)
            persistence_correct += np.count_nonzero(current == target)
            total_cells += target.size
            changed_correct += np.count_nonzero(correct & changed)
            changed_cells += np.count_nonzero(changed)

        predicted_grid = frames[0]
        for _ in range(ROLLOUT_STEPS):
            predicted_grid = predict_next_grid(model, name, predicted_grid, boundary_value)

        final_target = frames[ROLLOUT_STEPS]
        rollout_correct += np.count_nonzero(predicted_grid == final_target)
        rollout_persistence_correct += np.count_nonzero(frames[0] == final_target)
        rollout_cells += final_target.size
        exact_final_grids += int(np.array_equal(predicted_grid, final_target))

    return {
        "automaton": name,
        "simulations": len(paths),
        "one_step_accuracy": one_step_correct / total_cells,
        "one_step_persistence": persistence_correct / total_cells,
        "changed_cells": changed_cells,
        "changed_cell_accuracy": changed_correct / changed_cells if changed_cells else None,
        "ten_step_accuracy": rollout_correct / rollout_cells,
        "ten_step_persistence": rollout_persistence_correct / rollout_cells,
        "exact_final_grids": exact_final_grids,
    }


def main():
    model = joblib.load(MODEL_PATH)
    results = [evaluate_automaton(model, name) for name in AUTOMATA]

    for row in results:
        changed_score = row["changed_cell_accuracy"]
        changed_text = "N/A" if changed_score is None else f"{changed_score:.2%}"

        print(f"\n{row['automaton']} ({row['simulations']} test simulations)")
        print(f"  One-step model accuracy:       {row['one_step_accuracy']:.2%}")
        print(f"  One-step persistence accuracy: {row['one_step_persistence']:.2%}")
        print(f"  Accuracy on changed cells:     {changed_text}")
        print(f"  Ten-step model accuracy:       {row['ten_step_accuracy']:.2%}")
        print(f"  Ten-step persistence accuracy: {row['ten_step_persistence']:.2%}")
        print(f"  Exact final grids:             {row['exact_final_grids']}/{row['simulations']}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved test results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()