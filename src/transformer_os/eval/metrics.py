from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from statistics import mean
from typing import Any


@dataclass(slots=True)
class EpisodeMetrics:
    scenario: str
    success: bool
    steps: int
    total_reward: float
    final_phase: str
    failure_reason: str | None
    first_device_up_tick: int | None
    userspace_tick: int | None
    shell_online_tick: int | None
    total_wait_ticks: int
    action_history: list[str] = field(default_factory=list)
    phase_history: list[str] = field(default_factory=list)
    mean_policy_latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def aggregate_episode_metrics(episodes: list[EpisodeMetrics]) -> dict[str, Any]:
    if not episodes:
        raise ValueError("episodes must not be empty")

    summary = _aggregate_group(episodes)
    scenario_summaries: dict[str, dict[str, Any]] = {}
    for scenario_name in sorted({episode.scenario for episode in episodes}):
        scenario_group = [episode for episode in episodes if episode.scenario == scenario_name]
        scenario_summaries[scenario_name] = _aggregate_group(scenario_group)
    summary["by_scenario"] = scenario_summaries
    return summary


def _aggregate_group(episodes: list[EpisodeMetrics]) -> dict[str, Any]:
    success_count = sum(1 for episode in episodes if episode.success)
    failure_counts = Counter(episode.failure_reason or "none" for episode in episodes)
    return {
        "episodes": len(episodes),
        "success_rate": success_count / len(episodes),
        "mean_steps": mean(episode.steps for episode in episodes),
        "mean_reward": mean(episode.total_reward for episode in episodes),
        "mean_policy_latency_ms": mean(episode.mean_policy_latency_ms for episode in episodes),
        "mean_total_wait_ticks": mean(episode.total_wait_ticks for episode in episodes),
        "mean_first_device_up_tick": _optional_mean([episode.first_device_up_tick for episode in episodes]),
        "mean_userspace_tick": _optional_mean([episode.userspace_tick for episode in episodes]),
        "mean_shell_online_tick": _optional_mean([episode.shell_online_tick for episode in episodes]),
        "failure_counts": dict(sorted(failure_counts.items())),
    }


def _optional_mean(values: list[int | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return mean(present)
