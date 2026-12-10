from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier

from generate_dataset import DATASET_DIR, SPLIT_SEEDS
from network_data import AUTOMATA, load_simulation


MODEL_PATH = Path(__file__).resolve().parent / "models" / "cellular_mlp_15.joblib"
DIFFUSION = "13_diffusion"
MAX_EPOCHS = 60
PATIENCE = 10
SEED = 42


def load_split(split_name):
    input_parts = []
    target_parts = []
    automaton_rows = {}
    start = 0

    for name in AUTOMATA:
        for seed in SPLIT_SEEDS[split_name]:
            path = DATASET_DIR / split_name / name / f"seed_{seed}.npz"
            inputs, targets = load_simulation(path)
            input_parts.append(inputs)
            target_parts.append(targets)

        stop = sum(len(part) for part in target_parts)
        automaton_rows[name] = slice(start, stop)
        start = stop

    inputs = np.concatenate(input_parts)
    targets = np.concatenate(target_parts)
    return inputs, targets, automaton_rows


def make_labels(targets, automaton_rows):
    labels = targets.copy()
    rows = automaton_rows[DIFFUSION]
    labels[rows] = np.rint(labels[rows])
    return labels.astype(np.int64)


def main():
    print("Loading training and validation data...", flush=True)
    train_inputs, train_targets, train_rows = load_split("train")
    val_inputs, val_targets, val_rows = load_split("validation")

    train_labels = make_labels(train_targets, train_rows)
    val_labels = make_labels(val_targets, val_rows)
    classes = np.unique(train_labels)

    print(f"Automata: {len(AUTOMATA)}")
    print(f"Training inputs: {train_inputs.shape}")
    print(f"Validation inputs: {val_inputs.shape}")

    model = MLPClassifier(
        hidden_layer_sizes=(64, 64),
        activation="relu",
        solver="adam",
        batch_size=256,
        learning_rate_init=0.001,
        shuffle=False,
        random_state=SEED,
    )

    rng = np.random.default_rng(SEED)
    best_score = -1.0
    best_epoch = 0
    best_model = None
    best_scores = {}
    best_diffusion_mae = None

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(train_labels))
        model.partial_fit(train_inputs[order], train_labels[order], classes=classes)

        predictions = model.predict(val_inputs)
        scores = {
            name: float(np.mean(predictions[rows] == val_labels[rows]))
            for name, rows in val_rows.items()
        }
        mean_accuracy = float(np.mean(list(scores.values())))

        rows = val_rows[DIFFUSION]
        diffusion_mae = float(np.mean(np.abs(predictions[rows] - val_targets[rows])))

        print(
            f"Epoch {epoch:02d} | mean accuracy: {mean_accuracy:.2%} "
            f"| diffusion MAE: {diffusion_mae:.3f}",
            flush=True,
        )

        if mean_accuracy > best_score:
            best_score = mean_accuracy
            best_epoch = epoch
            best_model = deepcopy(model)
            best_scores = scores
            best_diffusion_mae = diffusion_mae
        elif epoch - best_epoch >= PATIENCE:
            break

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    print(f"\nBest epoch: {best_epoch}")
    for name, score in best_scores.items():
        print(f"  {name}: {score:.2%}")
    print(f"Mean validation accuracy: {best_score:.2%}")
    print(f"Diffusion MAE: {best_diffusion_mae:.3f}")
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()