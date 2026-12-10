from dataclasses import replace
from pathlib import Path
import numpy as np
from config import AutomatonConfig
from Default_models_run import get_all_experiments
from factory import AutomatonFactory
from storage import SimulationHistory


DATASET_DIR = Path(__file__).resolve().parent / "dataset"
STEPS_PER_SIMULATION = 10

SPLIT_SEEDS = {
    "train": range(0, 60),
    "validation": range(60, 80),
    "test": range(80, 100),
}


def make_dataset_config(base_config: AutomatonConfig, seed: int) -> AutomatonConfig:
    config = replace(base_config, seed=seed)
    rng = np.random.default_rng(seed)

    if config.rule_family == "elementary_1d":
        return replace(
            config,
            states=[0, 1],
            init_mode="random",
            init_params={"states": [0, 1]},
        )

    if config.rule_family == "sandpile":
        return replace(
            config,
            init_mode="random",
            init_params={"states": list(range(8))},
        )

    if config.rule_family == "langtons_ant":
        return replace(
            config,
            init_mode="random",
            init_params={"states": [0, 1], "probabilities": [0.9, 0.1]},
        )

    if config.rule_family == "generations" and config.init_mode == "center_impulse":
        return replace(
            config,
            init_mode="random",
            init_params={"states": [0, 1], "probabilities": [0.97, 0.03]},
        )

    if config.rule_family == "diffusion":
        matrix = np.zeros((config.height, config.width), dtype=float)
        row = rng.integers(config.height)
        col = rng.integers(config.width)
        matrix[row, col] = rng.uniform(50.0, 100.0)
        return replace(
            config,
            init_mode="matrix",
            init_params={"matrix": matrix.tolist()},
        )

    return config


def save_simulation(config: AutomatonConfig, output_path: Path) -> None:
    engine = AutomatonFactory.create_engine(config)
    history = SimulationHistory(metadata={"config": config.to_dict()})

    for generation in engine.run(STEPS_PER_SIMULATION):
        history.record(generation)

    history.save_to_npz(output_path, feature_vector=config.to_feature_vector())


def main() -> None:
    for base_config, _ in get_all_experiments():
        automaton_dir = base_config.name.lower()

        for split_name, seeds in SPLIT_SEEDS.items():
            output_dir = DATASET_DIR / split_name / automaton_dir
            output_dir.mkdir(parents=True, exist_ok=True)

            for seed in seeds:
                config = make_dataset_config(base_config, seed)
                output_path = output_dir / f"seed_{seed}.npz"
                save_simulation(config, output_path)

            print(f"Saved {len(seeds)} simulations to {output_dir}")


if __name__ == "__main__":
    main()