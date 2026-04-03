from __future__ import annotations

from transformer_os.train.curriculum import CurriculumScheduler
from transformer_os.train.ppo import PPOConfig, resolve_max_steps_per_episode


def test_curriculum_stages_and_dynamic_horizon() -> None:
    scheduler = CurriculumScheduler.default()

    assert [scenario.name for scenario in scheduler.scenarios] == [
        "boot_easy",
        "boot_net_required",
        "boot_device_delay",
        "boot_mild_pressure",
        "boot_long_horizon",
    ]
    assert [scenario.name for scenario in scheduler.validation_scenarios] == [
        "boot_net_required",
        "boot_mild_pressure",
        "boot_long_horizon",
    ]

    early_rollouts = scheduler.rollout_scenarios_for_iteration(0, 8, 4)
    late_rollouts = scheduler.rollout_scenarios_for_iteration(7, 8, 5)
    assert all(scenario.name == "boot_easy" for scenario in early_rollouts)
    assert late_rollouts[0].name == "boot_long_horizon"
    assert {scenario.name for scenario in late_rollouts} >= {
        "boot_easy",
        "boot_net_required",
        "boot_device_delay",
        "boot_mild_pressure",
    }

    config = PPOConfig(max_steps_per_episode=48)
    assert resolve_max_steps_per_episode(config, scheduler.evaluation_scenarios(include_holdout=True)) == 56
