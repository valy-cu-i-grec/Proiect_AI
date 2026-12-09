from dataclasses import replace
from pathlib import Path

from config import AutomatonConfig
from Default_models_run import get_default_experiments
from factory import AutomatonFactory
from storage import SimulationHistory


DATASET_DIR = Path(__file__).resolve().parent / "dataset"
STEPS_PER_SIMULATION = 10

SPLIT_SEEDS = {
    "train": range(0, 60),
    "validation": range(60, 80),
    "test": range(80, 100),
}


def get_dataset_configs() -> list[AutomatonConfig]:
    configs = []

    for config, _ in get_default_experiments():
        if config.rule_family == "elementary_1d":
            config = replace(
                config,
                states=[0, 1],
                init_mode="random",
                init_params={"states": [0, 1]},
            )

        elif config.rule_family == "sandpile":
            config = replace(
                config,
                init_mode="random",
                init_params={"states": list(range(8))},
            )

        configs.append(config)

    return configs


def save_simulation(config: AutomatonConfig, output_path: Path) -> None:
    engine = AutomatonFactory.create_engine(config)
    history = SimulationHistory(metadata={"config": config.to_dict()})

    for generation in engine.run(STEPS_PER_SIMULATION):
        history.record(generation)

    history.save_to_npz(output_path, feature_vector=config.to_feature_vector())


def main() -> None:
    for base_config in get_dataset_configs():
        automaton_dir = base_config.name.lower()

        for split_name, seeds in SPLIT_SEEDS.items():
            output_dir = DATASET_DIR / split_name / automaton_dir
            output_dir.mkdir(parents=True, exist_ok=True)

            for seed in seeds:
                config = replace(base_config, seed=seed)
                output_path = output_dir / f"seed_{seed}.npz"
                save_simulation(config, output_path)

            print(f"Saved {len(seeds)} simulations to {output_dir}")


if __name__ == "__main__":
    main()