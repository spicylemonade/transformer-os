from __future__ import annotations

from transformer_os.sim.state import BootState, ProcessState


def _render_process(process: ProcessState) -> str:
    return (
        f"{process.name}:{process.status.value}:{process.priority}:"
        f"{process.memory_pages}:{process.progress}:{process.wait_ticks}"
    )


def build_prompt(state: BootState, user_intent: str = "boot") -> str:
    device_text = ";".join(
        f"{name}:{state.devices[name].value}"
        for name in sorted(state.devices)
    )
    process_text = ";".join(
        _render_process(state.processes[name])
        for name in sorted(state.processes)
    )
    interrupt_text = ",".join(state.surfaced_interrupts) or "none"
    return (
        f"sc={state.scenario_name}\n"
        f"tk={state.tick} ph={state.phase.value} st={state.boot_stage} intent={user_intent}\n"
        f"mem={state.used_memory_pages}/{state.total_memory_pages}/{state.free_memory_pages} "
        f"heap={state.heap_pages_mapped} dirty={state.dirty_pages} frag={state.fragmented_pages} "
        f"low={int(state.low_memory_mapped)}\n"
        f"cfg=net:{int(state.shell_requires_net)} pressure:{state.memory_pressure_pages} "
        f"u_mem:{state.userspace_memory_target} log_t:{state.logger_ticks_required} "
        f"sh_t:{state.shell_ticks_required} sh_gap:{state.pages_needed_for_shell}\n"
        f"dev={device_text}\n"
        f"irq={interrupt_text}\n"
        f"proc={process_text}\n"
        f"term={state.terminal_mode}\n"
        f"last={state.last_action}\n"
        f"fx={state.last_effect}\n"
        "act="
    )


def summarize_state(state: BootState) -> str:
    devices = ", ".join(f"{name}={state.devices[name].value}" for name in sorted(state.devices))
    processes = ", ".join(
        f"{name}:{state.processes[name].status.value}/{state.processes[name].progress}"
        for name in sorted(state.processes)
    )
    return (
        f"phase={state.phase.value} tick={state.tick} stage={state.boot_stage} "
        f"mem={state.used_memory_pages}/{state.total_memory_pages} "
        f"dirty={state.dirty_pages} frag={state.fragmented_pages} "
        f"devices[{devices}] processes[{processes}]"
    )
