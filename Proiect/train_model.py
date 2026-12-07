from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier

from build_training_data import AUTOMATA, load_split


MODEL_PATH = Path(__file__).resolve().parent / "models" / "cellular_mlp.joblib"
MAX_EPOCHS = 60
PATIENCE = 10
SEED = 42


def accuracy_by_automaton(
    inputs: np.ndarray,
    targets: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, float]:
    automaton_ids = inputs[:, :len(AUTOMATA)].argmax(axis=1)
    scores = {}

    for automaton_id, name in enumerate(AUTOMATA):
        mask = automaton_ids == automaton_id
        scores[name] = float(np.mean(predictions[mask] == targets[mask]))

    return scores


def main() -> None:
    print("Loading training and validation data...")
    train_inputs, train_targets = load_split("train")
    val_inputs, val_targets = load_split("validation")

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
    classes = np.unique(train_targets)
    best_score = -1.0
    best_epoch = 0
    best_model = None

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(train_targets))
        model.partial_fit(train_inputs[order], train_targets[order], classes=classes)

        predictions = model.predict(val_inputs)
        scores = accuracy_by_automaton(val_inputs, val_targets, predictions)
        mean_accuracy = float(np.mean(list(scores.values())))

        details = " | ".join(
            f"{name}: {score:.2%}" for name, score in scores.items()
        )
        print(f"Epoch {epoch:02d} | {details} | mean: {mean_accuracy:.2%}")

        if mean_accuracy > best_score:
            best_score = mean_accuracy
            best_epoch = epoch
            best_model = deepcopy(model)
        elif epoch - best_epoch >= PATIENCE:
            print(f"Stopping after {PATIENCE} epochs without improvement.")
            break

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    print(f"Best epoch: {best_epoch}")
    print(f"Best mean validation accuracy: {best_score:.2%}")
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()