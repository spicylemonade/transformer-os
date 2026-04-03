from __future__ import annotations

from transformer_os.eval.baselines import scripted_policy
from transformer_os.runtime.shell import run_shell_command, shell_prompt
from transformer_os.sim.env import BootEnvironment
from transformer_os.sim.state import load_scenario_config


def _boot_to_shell():
    scenario = load_scenario_config("configs/scenarios/boot_easy.yaml")
    env = BootEnvironment(scenario)
    state = env.reset()
    while not state.shell_online:
        action = scripted_policy(env, state)
        result = env.step(action)
        state = result.state
        if result.terminated or result.truncated:
            break
    return state


def test_toy_shell_builtins_render_after_boot() -> None:
    state = _boot_to_shell()
    assert state.shell_online
    assert shell_prompt(state) == "tos:/# "

    devices = run_shell_command(state, "devices").output
    processes = run_shell_command(state, "ps").output
    memory = run_shell_command(state, "mem").output
    disk = run_shell_command(state, "disk").output
    resources = run_shell_command(state, "ls").output
    bootlog = run_shell_command(state, "bootlog").output
    clear = run_shell_command(state, "clear")
    unknown = run_shell_command(state, "bogus").output

    assert "DEVICE  STATUS" in devices
    assert "PIDLIKE  STATUS" in processes
    assert "mem used=" in memory
    assert "disk status=" in disk
    assert resources.startswith("resources")
    assert "toy terminal is ready." in bootlog
    assert clear.clear_screen is True
    assert unknown == "bogus: command not found"
