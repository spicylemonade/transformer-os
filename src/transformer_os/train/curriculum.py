from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from transformer_os.sim.state import ScenarioConfig, load_scenario_config


DEFAULT_TRAIN_SCENARIOS = (
    "configs/scenarios/boot_easy.yaml",
    "configs/scenarios/boot_device_delay.yaml",
    "configs/scenarios/boot_net_required.yaml",
    "configs/scenarios/boot_mild_pressure.yaml",
    "configs/scenarios/boot_long_horizon.yaml",
)
DEFAULT_VALIDATION_SCENARIOS = (
    "configs/scenarios/boot_net_required.yaml",
    "configs/scenarios/boot_mild_pressure.yaml",
    "configs/scenarios/boot_long_horizon.yaml",
)
DEFAULT_HOLDOUT_SCENARIOS = (
    "configs/scenarios/boot_memory_pressure.yaml",
)


def scenario_difficulty(scenario: ScenarioConfig) -> int:
    return (
        sum(scenario.device_probe_delays.values())
        + scenario.memory_pressure_pages
        + scenario.fragmented_pages_start
        + (2 if scenario.shell_requires_net else 0)
    )


def load_scenarios(paths: list[str] | tuple[str, ...], root: str | Path = ".") -> list[ScenarioConfig]:
    base = Path(root)
    return [load_scenario_config(base / path) for path in paths]


@dataclass(slots=True)
class CurriculumScheduler:
    scenarios: list[ScenarioConfig]
    validation_scenarios: list[ScenarioConfig]
    holdout_scenarios: list[ScenarioConfig]

    @classmethod
    def default(cls, root: str | Path = ".") -> "CurriculumScheduler":
        scenarios = load_scenarios(DEFAULT_TRAIN_SCENARIOS, root=root)
        ordered = sorted(scenarios, key=scenario_difficulty)
        validation = load_scenarios(DEFAULT_VALIDATION_SCENARIOS, root=root)
        holdout = load_scenarios(DEFAULT_HOLDOUT_SCENARIOS, root=root)
        return cls(
            ordered,
            sorted(validation, key=scenario_difficulty),
            holdout,
        )

    @classmethod
    def from_paths(
        cls,
        paths: list[str] | tuple[str, ...],
        root: str | Path = ".",
        holdout_paths: list[str] | tuple[str, ...] = DEFAULT_HOLDOUT_SCENARIOS,
    ) -> "CurriculumScheduler":
        scenarios = load_scenarios(paths, root=root)
        ordered = sorted(scenarios, key=scenario_difficulty)
        validation_count = max(1, min(len(ordered), 3))
        validation = ordered[-validation_count:]
        holdout = load_scenarios(holdout_paths, root=root) if holdout_paths else []
        return cls(ordered, validation, holdout)

    def scenario_for_iteration(self, iteration: int, total_iterations: int) -> ScenarioConfig:
        if not self.scenarios:
            raise ValueError("CurriculumScheduler requires at least one scenario")
        if len(self.scenarios) == 1:
            return self.scenarios[0]
        band = max(1, total_iterations // len(self.scenarios))
        index = min(len(self.scenarios) - 1, iteration // band)
        return self.scenarios[index]

    def rollout_scenarios_for_iteration(
        self,
        iteration: int,
        total_iterations: int,
        episodes_per_batch: int,
    ) -> list[ScenarioConfig]:
        current = self.scenario_for_iteration(iteration, total_iterations)
        stage_index = self.scenarios.index(current)
        available = self.scenarios[: stage_index + 1]
        emphasis = [current, *available]
        return [emphasis[index % len(emphasis)] for index in range(episodes_per_batch)]

    def evaluation_scenarios(self, include_holdout: bool = False) -> list[ScenarioConfig]:
        scenarios = list(self.validation_scenarios or self.scenarios)
        if include_holdout:
            scenarios.extend(self.holdout_scenarios)
        return scenarios

    def max_ticks(self, include_holdout: bool = False) -> int:
        scenarios = self.evaluation_scenarios(include_holdout=include_holdout)
        if not scenarios:
            raise ValueError("CurriculumScheduler requires at least one scenario")
        return max(scenario.max_ticks for scenario in scenarios)
