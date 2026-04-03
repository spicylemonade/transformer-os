from __future__ import annotations

from collections.abc import Callable
import random
import time

from transformer_os.eval.metrics import EpisodeMetrics, aggregate_episode_metrics
from transformer_os.sim.actions import ACTION_NAMES
from transformer_os.sim.env import BootEnvironment
from transformer_os.sim.state import BootPhase, BootState, DeviceStatus, ScenarioConfig


PolicyFn = Callable[[BootEnvironment, BootState, str], str]


def scripted_policy(env: BootEnvironment, state: BootState, user_intent: str = "boot") -> str:
    del user_intent
    for device_name in ("timer", "console", "disk", "net"):
        if state.devices[device_name] == DeviceStatus.IRQ:
            return f"ack_{device_name}_irq"

    if any(event.due_tick <= state.tick and not event.surfaced for event in state.pending_events):
        return "poll_devices"

    if state.phase == BootPhase.PRE_KERNEL:
        if not state.low_memory_mapped:
            return "map_low_memory"
        if state.devices["timer"] == DeviceStatus.OFF:
            return "probe_timer"
        return "advance_boot"

    if state.phase == BootPhase.KERNEL_INIT:
        if state.devices["console"] == DeviceStatus.OFF:
            return "probe_console"
        if state.devices["disk"] == DeviceStatus.OFF:
            return "probe_disk"
        if env.scenario.shell_requires_net and state.devices["net"] == DeviceStatus.OFF:
            return "probe_net"
        if state.heap_pages_mapped < 2 and state.free_memory_pages > 0:
            return "map_heap"
        if not state.init_spawned:
            return "spawn_init"
        if state.processes["init"].progress < env.scenario.init_ticks_required:
            return "schedule_init"
        if state.dirty_pages > env.scenario.dirty_page_target and state.devices["disk"] == DeviceStatus.UP:
            return "flush_dirty_pages"
        if not state.logger_spawned:
            return "spawn_logger"
        if not state.shell_spawned:
            return "spawn_shell"
        return "advance_boot"

    if state.phase == BootPhase.USERSPACE:
        if state.fragmented_pages > 1:
            return "compact_memory"
        if state.dirty_pages > env.scenario.dirty_page_target and state.devices["disk"] == DeviceStatus.UP:
            return "flush_dirty_pages"
        if state.heap_pages_mapped > 2 and state.free_memory_pages < env.scenario.memory_pressure_pages:
            return "free_caches"
        if state.processes["logger"].progress < env.scenario.logger_ticks_required:
            return "schedule_logger"
        if state.processes["shell"].progress < env.scenario.shell_ticks_required:
            return "schedule_shell"
        if not state.shell_online:
            return "userspace_tick"
        return "advance_boot"

    return "noop"


def greedy_policy(env: BootEnvironment, state: BootState, user_intent: str = "boot") -> str:
    del user_intent
    if state.phase == BootPhase.PRE_KERNEL:
        if state.devices["timer"] == DeviceStatus.IRQ:
            return "ack_timer_irq"
        if not state.low_memory_mapped:
            return "map_low_memory"
        if state.devices["timer"] == DeviceStatus.OFF:
            return "probe_timer"
        return "poll_devices"

    if state.devices["console"] == DeviceStatus.IRQ:
        return "ack_console_irq"
    if state.devices["disk"] == DeviceStatus.IRQ:
        return "ack_disk_irq"
    if state.devices["net"] == DeviceStatus.IRQ:
        return "ack_net_irq"
    if any(event.due_tick <= state.tick and not event.surfaced for event in state.pending_events):
        return "poll_devices"
    if state.devices["console"] == DeviceStatus.OFF:
        return "probe_console"
    if state.devices["disk"] == DeviceStatus.OFF:
        return "probe_disk"
    if env.scenario.shell_requires_net and state.devices["net"] == DeviceStatus.OFF:
        return "probe_net"
    if not state.init_spawned:
        return "spawn_init"
    if state.processes["init"].progress < env.scenario.init_ticks_required:
        return "schedule_init"
    if not state.shell_spawned:
        return "spawn_shell"
    if state.phase == BootPhase.KERNEL_INIT:
        return "advance_boot"
    if state.processes["shell"].progress < env.scenario.shell_ticks_required:
        return "schedule_shell"
    if state.dirty_pages > 0:
        return "flush_dirty_pages"
    return "userspace_tick"


def random_policy_factory(seed: int = 0) -> PolicyFn:
    rng = random.Random(seed)

    def random_policy(env: BootEnvironment, state: BootState, user_intent: str = "boot") -> str:
        del env, state, user_intent
        return rng.choice(ACTION_NAMES)

    return random_policy


def run_episode(
    scenario: ScenarioConfig,
    policy: PolicyFn,
    user_intent: str = "boot",
) -> EpisodeMetrics:
    env = BootEnvironment(scenario)
    state = env.reset()
    total_reward = 0.0
    action_history: list[str] = []
    phase_history = [state.phase.value]
    first_device_up_tick: int | None = None
    userspace_tick: int | None = None
    shell_online_tick: int | None = None
    latencies_ms: list[float] = []

    while True:
        start = time.perf_counter()
        action_name = policy(env, state, user_intent)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        action_history.append(action_name)
        result = env.step(action_name)
        state = result.state
        total_reward += result.reward
        phase_history.append(state.phase.value)

        if first_device_up_tick is None and any(status == DeviceStatus.UP for status in state.devices.values()):
            first_device_up_tick = state.tick
        if userspace_tick is None and state.phase == BootPhase.USERSPACE:
            userspace_tick = state.tick
        if shell_online_tick is None and state.shell_online:
            shell_online_tick = state.tick

        if result.terminated or result.truncated:
            break

    return EpisodeMetrics(
        scenario=scenario.name,
        success=state.completed,
        steps=len(action_history),
        total_reward=total_reward,
        final_phase=state.phase.value,
        failure_reason=state.failure_reason,
        first_device_up_tick=first_device_up_tick,
        userspace_tick=userspace_tick,
        shell_online_tick=shell_online_tick,
        total_wait_ticks=sum(process.wait_ticks for process in state.processes.values()),
        action_history=action_history,
        phase_history=phase_history,
        mean_policy_latency_ms=sum(latencies_ms) / len(latencies_ms),
    )


def evaluate_policy(
    policy: PolicyFn,
    scenarios: list[ScenarioConfig],
    episodes_per_scenario: int = 1,
    user_intent: str = "boot",
) -> tuple[list[EpisodeMetrics], dict[str, object]]:
    episodes: list[EpisodeMetrics] = []
    for scenario in scenarios:
        for _ in range(episodes_per_scenario):
            episodes.append(run_episode(scenario, policy, user_intent=user_intent))
    return episodes, aggregate_episode_metrics(episodes)
