from pathlib import Path
from typing import List, Tuple

from config import AutomatonConfig
from factory import AutomatonFactory
from storage import SimulationHistory

OUTPUT_DIR = Path("outputs")


def run_experiment(
    config: AutomatonConfig,
    steps: int,
    print_steps: bool = False,
) -> SimulationHistory:
    print(f"=== Testare {config.name} ({config.rule_family}) ===")

    engine = AutomatonFactory.create_engine(config)
    istoric = SimulationHistory(metadata={"config": config.to_dict()})

    for current_grid in engine.run(steps):
        istoric.record(current_grid)

        if print_steps:
            current_grid.pretty_print(config.symbols)
            if config.dimensions == "2d":
                print("-" * 20)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = config.name.lower().replace(" ", "_")

    json_path = OUTPUT_DIR / f"rezultate_{safe_name}.json"
    npz_path = OUTPUT_DIR / f"rezultate_{safe_name}.npz"

    istoric.save_to_json(json_path)
    istoric.save_to_npz(npz_path, feature_vector=config.to_feature_vector())

    distributie_finala = istoric.get_state_distribution(-1)
    stabilitate = istoric.find_stability_step()

    print(f"-> Export: '{json_path}' & '{npz_path}'")
    print(f"   Distributie finala ({steps} pasi): {distributie_finala}")
    if stabilitate is not None:
        print(f"   Stare stabila atinsa la pasul: {stabilitate}\n")
    else:
        print(f"   Sistemul inca evolueaza dupa {steps} pasi.\n")

    return istoric


def get_all_experiments() -> List[Tuple[AutomatonConfig, int]]:
    return [
        # 1. Elementary Cellular Automaton (Rule 30)
        (
            AutomatonConfig(
                name="01_Rule30",
                rule_family="elementary_1d",
                dimensions="1d",
                width=31,
                boundary="toroidal",
                neighborhood="1d",
                rule_params={"rule_number": 30},
                init_mode="center_impulse",
                init_params={"background": 0, "value": 1},
                symbols={0: " ", 1: "█"},
            ),
            15,
        ),
        # 2. Brian's Brain
        (
            AutomatonConfig(
                name="02_BriansBrain",
                rule_family="generations",
                dimensions="2d",
                height=12,
                width=12,
                boundary="toroidal",
                neighborhood="moore",
                rule_params={"birth": [2], "survive": [], "num_states": 3},
                init_mode="random",
                init_params={"states": [0, 1, 2], "probabilities": [0.70, 0.20, 0.10]},
                seed=42,
                symbols={0: ".", 1: "F", 2: "d"},
            ),
            10,
        ),
        # 3. Cyclic Cellular Automaton
        (
            AutomatonConfig(
                name="03_Cyclic",
                rule_family="cyclic",
                dimensions="2d",
                height=12,
                width=12,
                boundary="toroidal",
                neighborhood="moore",
                rule_params={"num_states": 4, "threshold": 2},
                init_mode="random",
                init_params={"states": [0, 1, 2, 3]},
                seed=42,
                symbols={0: "0", 1: "1", 2: "2", 3: "3"},
            ),
            10,
        ),
        # 4. Langton's Ant
        (
            AutomatonConfig(
                name="04_LangtonsAnt",
                rule_family="langtons_ant",
                dimensions="2d",
                height=15,
                width=15,
                boundary="toroidal",
                neighborhood="von_neumann",
                rule_params={"turn_rule": "RL", "start_dir": 0},
                init_mode="empty",
                init_params={"default_val": 0},
                symbols={0: ".", 1: "#"},
            ),
            25,
        ),
        # 5. Forest Fire
        (
            AutomatonConfig(
                name="05_ForestFire",
                rule_family="forest_fire",
                dimensions="2d",
                height=10,
                width=10,
                boundary="fixed",
                fixed_value="empty",
                states=["empty", "tree", "fire"],
                neighborhood="moore",
                rule_params={"p_growth": 0.05, "p_ignite": 0.001},
                init_mode="random",
                init_params={
                    "states": ["empty", "tree", "fire"],
                    "probabilities": [0.50, 0.45, 0.05],
                },
                seed=42,
                symbols={"empty": ".", "tree": "T", "fire": "F"},
            ),
            10,
        ),
        # 6. Sandpile Model
        (
            AutomatonConfig(
                name="06_Sandpile",
                rule_family="sandpile",
                dimensions="2d",
                height=9,
                width=9,
                boundary="fixed",
                fixed_value=0,
                neighborhood="von_neumann",
                rule_params={"threshold": 4},
                init_mode="center_impulse",
                init_params={"background": 0, "value": 1000},
                symbols={},
            ),
            15,
        ),
        # 7. Traffic Simulation (Nagel-Schreckenberg)
        (
            AutomatonConfig(
                name="07_Traffic",
                rule_family="traffic",
                dimensions="1d",
                width=30,
                boundary="toroidal",
                neighborhood="1d",
                rule_params={"max_velocity": 5, "p_brake": 0.2},
                init_mode="random",
                init_params={
                    "states": [-1, 0, 1, 2],
                    "probabilities": [0.65, 0.15, 0.10, 0.10],
                },
                seed=42,
                symbols={-1: ".", 0: "0", 1: "1", 2: "2", 3: "3", 4: "4", 5: "5"},
            ),
            15,
        ),
        # 8. Predator-Prey Grid
        (
            AutomatonConfig(
                name="08_PredatorPrey",
                rule_family="ecosystem",
                dimensions="2d",
                height=12,
                width=12,
                boundary="toroidal",
                states=["EMPTY", "RABBIT", "FOX"],
                neighborhood="moore",
                rule_params={
                    "use_grass": False,
                    "rabbit_reproduce_turns": 3,
                    "fox_init_energy": 6,
                    "fox_food_value": 5,
                },
                init_mode="random",
                init_params={
                    "states": ["EMPTY", "RABBIT", "FOX"],
                    "probabilities": [0.65, 0.25, 0.10],
                },
                seed=42,
                symbols={"EMPTY": ".", "RABBIT": "R", "FOX": "F"},
            ),
            15,
        ),
        # 9. Epidemic Simulation (SIR)
        (
            AutomatonConfig(
                name="09_Epidemic",
                rule_family="epidemic",
                dimensions="2d",
                height=12,
                width=12,
                boundary="fixed",
                fixed_value="R",
                states=["S", "I", "R"],
                neighborhood="moore",
                rule_params={
                    "mode": "probabilistic",
                    "p_infect": 0.35,
                    "recovery_turns": 3,
                },
                init_mode="random",
                init_params={
                    "states": ["S", "I", "R"],
                    "probabilities": [0.90, 0.10, 0.00],
                },
                seed=42,
                symbols={"S": ".", "I": "I", "R": "R"},
            ),
            12,
        ),
        # 10. Schelling Segregation Model
        (
            AutomatonConfig(
                name="10_Schelling",
                rule_family="schelling",
                dimensions="2d",
                height=12,
                width=12,
                boundary="fixed",
                fixed_value=".",
                states=[".", "A", "B"],
                neighborhood="moore",
                rule_params={"tolerance": 0.4, "empty_state": "."},
                init_mode="random",
                init_params={
                    "states": [".", "A", "B"],
                    "probabilities": [0.20, 0.40, 0.40],
                },
                seed=42,
                symbols={".": ".", "A": "A", "B": "B"},
            ),
            15,
        ),
        # 11. Voter Model
        (
            AutomatonConfig(
                name="11_Voter",
                rule_family="voter",
                dimensions="2d",
                height=12,
                width=12,
                boundary="toroidal",
                states=["A", "B"],
                neighborhood="moore",
                rule_params={"mode": "majority"},
                init_mode="random",
                init_params={"states": ["A", "B"], "probabilities": [0.50, 0.50]},
                seed=42,
                symbols={"A": "A", "B": "B"},
            ),
            10,
        ),
        # 12. Crystal Growth
        (
            AutomatonConfig(
                name="12_CrystalGrowth",
                rule_family="generations",
                dimensions="2d",
                height=15,
                width=15,
                boundary="fixed",
                fixed_value=0,
                neighborhood="moore",
                rule_params={
                    "birth": [1],
                    "survive": [0, 1, 2, 3, 4, 5, 6, 7, 8],
                    "num_states": 2,
                },
                init_mode="center_impulse",
                init_params={"background": 0, "value": 1},
                symbols={0: ".", 1: "*"},
            ),
            10,
        ),
        # 13. Diffusion / Heat Simulation
        (
            AutomatonConfig(
                name="13_Diffusion",
                rule_family="diffusion",
                dimensions="2d",
                height=9,
                width=9,
                boundary="fixed",
                fixed_value=0.0,
                neighborhood="von_neumann",
                rule_params={"alpha": None},
                init_mode="center_impulse",
                init_params={"background": 0.0, "value": 100.0},
                symbols={},
            ),
            10,
        ),
        # 14. Falling Sand
        (
            AutomatonConfig(
                name="14_FallingSand",
                rule_family="falling_sand",
                dimensions="2d",
                height=12,
                width=12,
                boundary="fixed",
                fixed_value="ROCK",
                states=["EMPTY", "SAND", "ROCK", "WATER"],
                neighborhood="moore",
                rule_params={},
                init_mode="random",
                init_params={
                    "states": ["EMPTY", "SAND", "ROCK", "WATER"],
                    "probabilities": [0.60, 0.20, 0.05, 0.15],
                },
                seed=42,
                symbols={"EMPTY": ".", "SAND": "s", "ROCK": "#", "WATER": "~"},
            ),
            12,
        ),
        # 15. Artificial Ecosystem
        (
            AutomatonConfig(
                name="15_ArtificialEcosystem",
                rule_family="ecosystem",
                dimensions="2d",
                height=12,
                width=12,
                boundary="toroidal",
                states=["EMPTY", "GRASS", "RABBIT", "FOX"],
                neighborhood="moore",
                rule_params={
                    "use_grass": True,
                    "p_grass_growth": 0.10,
                    "rabbit_init_energy": 6,
                    "rabbit_food_value": 4,
                    "rabbit_reproduce_energy": 10,
                    "fox_init_energy": 8,
                    "fox_food_value": 6,
                    "fox_reproduce_energy": 14,
                },
                init_mode="random",
                init_params={
                    "states": ["EMPTY", "GRASS", "RABBIT", "FOX"],
                    "probabilities": [0.40, 0.35, 0.18, 0.07],
                },
                seed=42,
                symbols={"EMPTY": ".", "GRASS": ",", "RABBIT": "R", "FOX": "F"},
            ),
            15,
        ),
    ]


def run(print_steps: bool = False) -> None:
    print("Pornim toate cele 15 simulari si exportul JSON + NPZ...\n")
    for config, steps in get_all_experiments():
        run_experiment(config, steps, print_steps=print_steps)


if __name__ == "__main__":
    run(print_steps=False)