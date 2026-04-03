from __future__ import annotations

from transformer_os.eval.baselines import evaluate_policy, greedy_policy, random_policy_factory, scripted_policy
from transformer_os.sim.state import load_scenario_config


def test_baseline_eval_smoke() -> None:
    scenario = load_scenario_config("configs/scenarios/boot_easy.yaml")
    holdout = load_scenario_config("configs/scenarios/boot_memory_pressure.yaml")

    scripted_episodes, scripted_summary = evaluate_policy(scripted_policy, [scenario, holdout])
    greedy_episodes, greedy_summary = evaluate_policy(greedy_policy, [scenario])
    random_episodes, random_summary = evaluate_policy(random_policy_factory(seed=3), [scenario])

    assert scripted_summary["episodes"] == 2
    assert scripted_summary["success_rate"] == 1.0
    assert len(scripted_episodes[0].action_history) > 0
    assert scripted_summary["by_scenario"]["boot_easy"]["success_rate"] == 1.0
    assert scripted_summary["by_scenario"]["boot_memory_pressure"]["success_rate"] == 1.0

    assert greedy_summary["episodes"] == 1
    assert len(greedy_episodes[0].action_history) > 0

    assert random_summary["episodes"] == 1
    assert len(random_episodes[0].action_history) > 0
