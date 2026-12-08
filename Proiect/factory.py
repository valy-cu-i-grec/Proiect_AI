from engine import AutomatonEngine, CellularRule
from grid import Grid
from config import AutomatonConfig

from Default_Models.Elem1DRule import Elementary1DRule
from Default_Models.forest_fire import ForestFireRule
from Default_Models.sandpile import SandpileRule
from Default_Models.generations import GenerationsRule
from Default_Models.cyclic import CyclicRule
from Default_Models.voter import VoterRule
from Default_Models.diffusion import DiffusionRule
from Default_Models.epidemic import EpidemicRule
from Default_Models.langtons_ant import LangtonsAntRule
from Default_Models.traffic import TrafficRule
from Default_Models.schelling import SchellingRule
from Default_Models.falling_sand import FallingSandRule
from Default_Models.ecosystem import EcosystemRule


class AutomatonFactory:

    @staticmethod
    def create_rule(config: AutomatonConfig) -> CellularRule:
        fam = config.rule_family
        params = config.rule_params

        if fam == "elementary_1d":
            return Elementary1DRule(
                rule_number=params.get("rule_number", 30)
            )

        if fam == "forest_fire":
            return ForestFireRule(
                p_growth=params.get("p_growth", 0.05),
                p_ignite=params.get("p_ignite", 0.0001),
                neighborhood=config.neighborhood,
                radius=config.radius,
                seed=config.seed,
            )

        if fam == "sandpile":
            return SandpileRule(
                threshold=params.get("threshold", 4),
                neighborhood=config.neighborhood,
                radius=config.radius,
            )

        if fam == "generations":
            return GenerationsRule(
                birth=params.get("birth", (2,)),
                survive=params.get("survive", ()),
                num_states=params.get("num_states", 3),
                neighborhood=config.neighborhood,
                radius=config.radius,
            )

        if fam == "cyclic":
            return CyclicRule(
                num_states=params.get("num_states", 4),
                threshold=params.get("threshold", 2),
                neighborhood=config.neighborhood,
                radius=config.radius,
            )

        if fam == "voter":
            return VoterRule(
                mode=params.get("mode", "majority"),
                neighborhood=config.neighborhood,
                radius=config.radius,
                seed=config.seed,
            )

        if fam == "diffusion":
            return DiffusionRule(
                alpha=params.get("alpha", None),
                neighborhood=config.neighborhood,
                radius=config.radius,
            )

        if fam == "epidemic":
            return EpidemicRule(
                mode=params.get("mode", "probabilistic"),
                p_infect=params.get("p_infect", 0.3),
                infection_threshold=params.get("infection_threshold", 2),
                recovery_turns=params.get("recovery_turns", 3),
                neighborhood=config.neighborhood,
                radius=config.radius,
                seed=config.seed,
            )

        if fam == "langtons_ant":
            return LangtonsAntRule(
                turn_rule=params.get("turn_rule", "RL"),
                start_pos=params.get("start_pos", None),
                start_dir=params.get("start_dir", 0),
            )

        if fam == "traffic":
            return TrafficRule(
                max_velocity=params.get("max_velocity", 5),
                p_brake=params.get("p_brake", 0.2),
                seed=config.seed,
            )

        if fam == "schelling":
            return SchellingRule(
                tolerance=params.get("tolerance", 0.4),
                empty_state=params.get("empty_state", "."),
                neighborhood=config.neighborhood,
                radius=config.radius,
                seed=config.seed,
            )

        if fam == "falling_sand":
            return FallingSandRule(
                empty_state=params.get("empty_state", "EMPTY"),
                sand_state=params.get("sand_state", "SAND"),
                rock_state=params.get("rock_state", "ROCK"),
                water_state=params.get("water_state", "WATER"),
                seed=config.seed,
            )

        if fam == "ecosystem":
            return EcosystemRule(
                use_grass=params.get("use_grass", False),
                p_grass_growth=params.get("p_grass_growth", 0.08),
                rabbit_init_energy=params.get("rabbit_init_energy", 6),
                rabbit_food_value=params.get("rabbit_food_value", 4),
                rabbit_reproduce_turns=params.get("rabbit_reproduce_turns", 3),
                rabbit_reproduce_energy=params.get("rabbit_reproduce_energy", 10),
                fox_init_energy=params.get("fox_init_energy", 8),
                fox_food_value=params.get("fox_food_value", 6),
                fox_reproduce_energy=params.get("fox_reproduce_energy", 14),
                neighborhood=config.neighborhood,
                seed=config.seed,
            )

        raise ValueError(f"Nu exista o regula implementata pentru familia: {fam}")

    @staticmethod
    def create_grid(config: AutomatonConfig) -> Grid:
        init_mode = config.init_mode.lower()
        init_params = config.init_params
        is_float = config.rule_family == "diffusion"

        if init_mode == "matrix":
            if "matrix" not in init_params:
                raise ValueError("init_mode='matrix' necesita cheia 'matrix' in init_params")
            return Grid.from_matrix(
                init_params["matrix"],
                boundary=config.boundary,
                fixed_value=config.fixed_value,
                states=config.states,
                seed=config.seed,
            )

        grid_kwargs = {
            "boundary": config.boundary,
            "fixed_value": float(config.fixed_value) if (is_float and config.fixed_value is not None) else config.fixed_value,
            "states": config.states,
            "seed": config.seed,
        }
        if config.dimensions == "1d":
            grid = Grid.one_dimensional(config.width, **grid_kwargs)
        else:
            grid = Grid(config.height, config.width, **grid_kwargs)

        if init_mode == "empty":
            default_val = init_params.get("default_val", 0.0 if is_float else 0)
            if is_float:
                default_val = float(default_val)
            grid.init_empty(default_val)

        elif init_mode == "center_impulse":
            bg_val = init_params.get("background", 0.0 if is_float else 0)
            center_val = init_params.get("value", 100.0 if is_float else 1)
            if is_float:
                bg_val = float(bg_val)
                center_val = float(center_val)
            grid.init_empty(bg_val)
            grid.set_cell(grid.height // 2, grid.width // 2, center_val)

        elif init_mode == "random":
            states = init_params.get("states", config.states or [0, 1])
            probabilities = init_params.get("probabilities", None)
            grid.init_random(states=states, probabilities=probabilities)

        else:
            raise ValueError(
                f"init_mode necunoscut: {init_mode} "
                "(acceptate: 'empty', 'center_impulse', 'random', 'matrix')"
            )

        return grid

    @staticmethod
    def create_engine(config: AutomatonConfig) -> AutomatonEngine:
        grid = AutomatonFactory.create_grid(config)
        rule = AutomatonFactory.create_rule(config)
        return AutomatonEngine(grid, rule)