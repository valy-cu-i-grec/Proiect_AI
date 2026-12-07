from pathlib import Path
from typing import List, Tuple

from config import AutomatonConfig
from factory import AutomatonFactory
from storage import SimulationHistory

OUTPUT_DIR = Path("outputs")


def run_experiment(
    config: AutomatonConfig,
    steps: int,
    print_steps: bool = True,
) -> SimulationHistory:
    print(f"=== Testare {config.name} ({config.rule_family}) ===")

    engine = AutomatonFactory.create_engine(config)
    istoric = SimulationHistory(metadata={"config": config.to_dict()})

    for pas, current_grid in enumerate(engine.run(steps)):
        istoric.record(current_grid)

        if print_steps:
            current_grid.pretty_print(config.symbols)
            if config.dimensions == "2d":
                print("-" * 20)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = config.name.lower()

    json_path = OUTPUT_DIR / f"rezultate_{safe_name}.json"
    npz_path = OUTPUT_DIR / f"rezultate_{safe_name}.npz"

    istoric.save_to_json(json_path)
    istoric.save_to_npz(npz_path, feature_vector=config.to_feature_vector())

    print(f"-> Export JSON salvat in: '{json_path}'")
    print(f"-> Export NPZ (ML) salvat in: '{npz_path}'")

    distributie_finala = istoric.get_state_distribution(-1)
    stabilitate = istoric.find_stability_step()

    print("-> Analiza simularii:")
    print(f"   Distributia starilor la final: {distributie_finala}")
    if stabilitate is not None:
        print(f"   Sistemul a atins starea stabila la pasul: {stabilitate}\n")
    else:
        print(f"   Sistemul inca evolueaza dupa {steps} pasi.\n")

    return istoric


def get_default_experiments() -> List[Tuple[AutomatonConfig, int]]:
    rule30_cfg = AutomatonConfig(
        name="Rule30",
        rule_family="elementary_1d",
        dimensions="1d",
        width=31,
        boundary="toroidal",
        neighborhood="1d",
        rule_params={"rule_number": 30},
        init_mode="center_impulse",
        init_params={"background": 0, "value": 1},
        symbols={0: " ", 1: "█"},
    )

    forest_cfg = AutomatonConfig(
        name="ForestFire",
        rule_family="forest_fire",
        dimensions="2d",
        height=10,
        width=10,
        boundary="fixed",
        fixed_value="empty",
        states=["empty", "tree", "fire"],
        neighborhood="moore",
        rule_params={"p_growth": 0.05, "p_ignite": 0.0001},
        init_mode="random",
        init_params={
            "states": ["empty", "tree", "fire"],
            "probabilities": [0.50, 0.49, 0.01],
        },
        seed=42,
        symbols={"empty": ".", "tree": "T", "fire": "F"},
    )

    sandpile_cfg = AutomatonConfig(
        name="Sandpile",
        rule_family="sandpile",
        dimensions="2d",
        height=9,
        width=9,
        boundary="fixed",
        fixed_value=0,
        neighborhood="von_neumann",
        rule_params={"threshold": 4},
        init_mode="center_impulse",
        init_params={"background": 0, "value": 10000},
        symbols={},
    )

    return [
        (rule30_cfg, 15),
        (forest_cfg, 5),
        (sandpile_cfg, 10),
    ]


def run() -> None:
    print("Pornim simularile generalizate si exportul de fisiere...\n")
    for config, steps in get_default_experiments():
        run_experiment(config, steps)


if __name__ == "__main__":
    run()