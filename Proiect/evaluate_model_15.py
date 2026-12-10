import csv
import json
from pathlib import Path

import joblib
import numpy as np

from generate_dataset import DATASET_DIR, SPLIT_SEEDS
from network_data import AUTOMATA, INPUT_SIZE, encode_grids
from train_model import DIFFUSION, MODEL_PATH


RESULTS_PATH = Path(__file__).resolve().parent / "results" / "test_metrics_15.csv"
STEPS = 10


def predict_grids(model, grids, config, state_map):
    inputs = encode_grids(grids, config, state_map)
    return model.predict(inputs).reshape(grids.shape)


def calculate_metrics(name, horizon, targets, predictions, baseline):
    target_labels = np.rint(targets) if name == DIFFUSION else targets
    baseline_labels = np.rint(baseline) if name == DIFFUSION else baseline

    correct = predictions == target_labels
    changed = baseline_labels != target_labels
    changed_count = int(np.count_nonzero(changed))

    return {
        "automaton": name,
        "horizon": horizon,
        "evaluated_grids": len(targets),
        "accuracy": float(correct.mean()),
        "persistence_accuracy": float((baseline_labels == target_labels).mean()),
        "changed_cells": changed_count,
        "changed_cell_accuracy": float(correct[changed].mean()) if changed_count else None,
        "fully_correct_grids": int(correct.all(axis=(1, 2)).sum()),
        "diffusion_mae": (
            float(np.abs(predictions - targets).mean()) if name == DIFFUSION else None
        ),
        "diffusion_persistence_mae": (
            float(np.abs(baseline - targets).mean()) if name == DIFFUSION else None
        ),
    }


def evaluate_automaton(model, name):
    current_grids = []
    next_grids = []
    one_step_predictions = []
    initial_grids = []
    final_grids = []
    final_predictions = []

    for seed in SPLIT_SEEDS["test"]:
        path = DATASET_DIR / "test" / name / f"seed_{seed}.npz"

        with np.load(path) as data:
            frames = data["frames"]
            config = json.loads(data["metadata_json"].item())["config"]
            state_map = json.loads(data["state_map_json"].item())

        if len(frames) < STEPS + 1:
            raise ValueError(f"Expected at least {STEPS + 1} generations in {path}")

        current = frames[:STEPS]
        targets = frames[1:STEPS + 1]

        current_grids.append(current)
        next_grids.append(targets)
        one_step_predictions.append(predict_grids(model, current, config, state_map))

        predicted = frames[:1]
        for _ in range(STEPS):
            predicted = predict_grids(model, predicted, config, state_map)

        initial_grids.append(frames[0])
        final_grids.append(frames[STEPS])
        final_predictions.append(predicted[0])

    one_step = calculate_metrics(
        name, 1,
        np.concatenate(next_grids),
        np.concatenate(one_step_predictions),
        np.concatenate(current_grids),
    )
    ten_steps = calculate_metrics(
        name, STEPS,
        np.stack(final_grids),
        np.stack(final_predictions),
        np.stack(initial_grids),
    )
    return one_step, ten_steps


def main():
    model = joblib.load(MODEL_PATH)
    if model.n_features_in_ != INPUT_SIZE:
        raise ValueError(f"Expected {INPUT_SIZE} model inputs, found {model.n_features_in_}")

    results = []

    for name in AUTOMATA:
        one, ten = evaluate_automaton(model, name)
        results.extend([one, ten])

        changed = one["changed_cell_accuracy"]
        changed_text = f"{changed:.2%}" if changed is not None else "N/A"

        print(
            f"{name:24} | 1 step: {one['accuracy']:.2%} "
            f"| copy: {one['persistence_accuracy']:.2%} "
            f"| changed: {changed_text} "
            f"| 10 steps: {ten['accuracy']:.2%} "
            f"| full grids: {ten['fully_correct_grids']}/{ten['evaluated_grids']}",
            flush=True,
        )

        if name == DIFFUSION:
            print(
                f"  Temperature MAE: {one['diffusion_mae']:.3f} at 1 step, "
                f"{ten['diffusion_mae']:.3f} at 10 steps"
            )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    for horizon in (1, STEPS):
        scores = [row["accuracy"] for row in results if row["horizon"] == horizon]
        print(f"Mean test accuracy at {horizon} step(s): {np.mean(scores):.2%}")

    print(f"Saved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()