from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


# Toate cele 13 familii care acopera lista completa de 15 automate celulare
KNOWN_RULE_FAMILIES = (
    "elementary_1d",
    "forest_fire",
    "sandpile",
    "generations",
    "cyclic",
    "voter",
    "diffusion",
    "epidemic",
    "langtons_ant",
    "traffic",
    "schelling",
    "falling_sand",
    "ecosystem",
)
KNOWN_NEIGHBORHOODS = ("1d", "von_neumann", "moore")
KNOWN_BOUNDARIES = ("toroidal", "fixed")


@dataclass
class AutomatonConfig:
    name: str
    rule_family: str
    dimensions: str = "2d"
    height: int = 20
    width: int = 20
    boundary: str = "toroidal"
    fixed_value: Any = None
    states: Optional[List[Any]] = None
    neighborhood: str = "moore"
    radius: int = 1
    rule_params: Dict[str, Any] = field(default_factory=dict)
    init_mode: str = "random"
    init_params: Dict[str, Any] = field(default_factory=dict)
    seed: Optional[int] = None
    symbols: Dict[Any, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rule_family = self.rule_family.lower()
        self.dimensions = self.dimensions.lower()
        self.boundary = self.boundary.lower()
        self.neighborhood = self.neighborhood.lower()

        if self.dimensions == "1d":
            self.height = 1

        if self.rule_family not in KNOWN_RULE_FAMILIES:
            raise ValueError(
                f"Familie de regula necunoscuta: {self.rule_family}. "
                f"Acceptate: {KNOWN_RULE_FAMILIES}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AutomatonConfig:
        return cls(**data)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> AutomatonConfig:
        return cls.from_dict(json.loads(json_str))

    def to_feature_vector(self) -> List[float]:

        features: List[float] = []

        for fam in KNOWN_RULE_FAMILIES:
            features.append(1.0 if self.rule_family == fam else 0.0)

        for nb in KNOWN_NEIGHBORHOODS:
            features.append(1.0 if self.neighborhood == nb else 0.0)

        for bnd in KNOWN_BOUNDARIES:
            features.append(1.0 if self.boundary == bnd else 0.0)

        p = self.rule_params
        features.append(float(self.radius))
        features.append(float(p.get("rule_number", 0)) / 255.0)
        features.append(float(p.get("p_growth", p.get("p_grass_growth", 0.0))))
        features.append(float(p.get("p_ignite", p.get("p_infect", 0.0))))
        features.append(float(p.get("threshold", p.get("infection_threshold", 0))) / 10.0)
        features.append(float(p.get("num_states", 0)) / 10.0)
        features.append(float(p.get("alpha", 0.0) or 0.0))
        features.append(float(p.get("recovery_turns", 0)) / 10.0)
        features.append(float(p.get("max_velocity", 0)) / 10.0)
        features.append(float(p.get("p_brake", 0.0)))
        features.append(float(p.get("tolerance", 0.0)))

        return features