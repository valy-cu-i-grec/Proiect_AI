from engine import AutomatonEngine, CellularRule
from grid import Grid
from config import AutomatonConfig

from Default_Models.Elem1DRule import Elementary1DRule
from Default_Models.forest_fire import ForestFireRule
from Default_Models.sandpile import SandpileRule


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

        raise ValueError(f"Nu exista o regula implementata pentru familia: {fam}")

    @staticmethod
    def create_grid(config: AutomatonConfig) -> Grid:
        init_mode = config.init_mode.lower()
        init_params = config.init_params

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
            "fixed_value": config.fixed_value,
            "states": config.states,
            "seed": config.seed,
        }
        if config.dimensions == "1d":
            grid = Grid.one_dimensional(config.width, **grid_kwargs)
        else:
            grid = Grid(config.height, config.width, **grid_kwargs)

        if init_mode == "empty":
            default_val = init_params.get("default_val", 0)
            grid.init_empty(default_val)

        elif init_mode == "center_impulse":
            bg_val = init_params.get("background", 0)
            center_val = init_params.get("value", 1)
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