from __future__ import annotations

from transformer_os.eval.baselines import scripted_policy
from transformer_os.sim.env import BootEnvironment
from transformer_os.sim.state import load_scenario_config


def test_simulator_is_deterministic() -> None:
    scenario = load_scenario_config("configs/scenarios/boot_easy.yaml")

    def rollout_trace() -> list[tuple[str, float, str, bool]]:
        env = BootEnvironment(scenario)
        state = env.reset()
        trace: list[tuple[str, float, str, bool]] = []
        while True:
            action = scripted_policy(env, state)
            result = env.step(action)
            trace.append(
                (
                    action,
                    round(result.reward, 6),
                    result.state.last_effect,
                    result.state.completed,
                )
            )
            state = result.state
            if result.terminated or result.truncated:
                return trace

    assert rollout_trace() == rollout_trace()
