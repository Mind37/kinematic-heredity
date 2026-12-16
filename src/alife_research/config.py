"""Run configs: a TOML file with base parameters and named profiles (`quick` for laptops, `full` for real runs).

    name = "springs-parity"
    seed = 0
    device = "auto"
    profile = "quick"

    [params]
    steps = 600

    [profiles.quick]
    steps = 120
"""

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from alife_research.device import PREFERENCES


@dataclass(frozen=True)
class RunConfig:
    name: str
    seed: int
    device: str
    profile: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunConfig":
        return cls(data["name"], data["seed"], data["device"], data["profile"], dict(data["params"]))


def load_config(path: str | Path, profile: str | None = None, device: str | None = None) -> RunConfig:
    """Reads a config, applying the chosen profile's parameters over the base ones. Arguments override the file."""
    raw = tomllib.loads(Path(path).read_text())
    profiles = raw.get("profiles", {})
    chosen = profile or raw.get("profile", "quick")
    if chosen not in profiles:
        raise ValueError(f"profile {chosen!r} not in {path}; available: {sorted(profiles)}")
    chosen_device = device or raw.get("device", "auto")
    if chosen_device not in PREFERENCES:
        raise ValueError(f"device must be one of {PREFERENCES}, not {chosen_device!r}")
    return RunConfig(
        name=raw["name"],
        seed=int(raw.get("seed", 0)),
        device=chosen_device,
        profile=chosen,
        params={**raw.get("params", {}), **profiles[chosen]},
    )
