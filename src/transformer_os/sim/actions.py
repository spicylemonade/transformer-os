from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ActionSpec:
    name: str
    description: str


ACTION_SPECS: tuple[ActionSpec, ...] = (
    ActionSpec("advance_boot", "Advance the machine to the next boot phase when prerequisites are met."),
    ActionSpec("map_low_memory", "Map low memory pages needed by early boot."),
    ActionSpec("map_heap", "Reserve heap pages for kernel and userspace services."),
    ActionSpec("probe_console", "Start probing the console device."),
    ActionSpec("probe_disk", "Start probing the disk device."),
    ActionSpec("probe_timer", "Start probing the timer device."),
    ActionSpec("probe_net", "Start probing the net device."),
    ActionSpec("poll_devices", "Poll device completion queues and surface pending interrupts."),
    ActionSpec("ack_console_irq", "Acknowledge the console interrupt and mark the device ready."),
    ActionSpec("ack_disk_irq", "Acknowledge the disk interrupt and mark the device ready."),
    ActionSpec("ack_timer_irq", "Acknowledge the timer interrupt and mark the device ready."),
    ActionSpec("ack_net_irq", "Acknowledge the net interrupt and mark the device ready."),
    ActionSpec("spawn_init", "Create the init process once kernel services are ready."),
    ActionSpec("spawn_logger", "Create the logger service after init has started."),
    ActionSpec("spawn_shell", "Create the shell process after the console is available."),
    ActionSpec("schedule_init", "Schedule the init process for one tick."),
    ActionSpec("schedule_logger", "Schedule the logger process for one tick."),
    ActionSpec("schedule_shell", "Schedule the shell process for one tick."),
    ActionSpec("userspace_tick", "Let the ready userspace session advance."),
    ActionSpec("flush_dirty_pages", "Flush dirty pages to disk and reduce pressure."),
    ActionSpec("free_caches", "Release cache pages when memory is tight."),
    ActionSpec("compact_memory", "Compact memory to reclaim fragmented pages."),
    ActionSpec("yield_cpu", "Yield the current timeslice without choosing work."),
    ActionSpec("noop", "Take no action and burn one tick."),
)

ACTION_NAMES: tuple[str, ...] = tuple(spec.name for spec in ACTION_SPECS)
ACTION_INDEX: dict[str, int] = {name: index for index, name in enumerate(ACTION_NAMES)}


def action_name(action_index: int) -> str:
    return ACTION_NAMES[action_index]


def action_index(action_name_value: str) -> int:
    try:
        return ACTION_INDEX[action_name_value]
    except KeyError as exc:
        raise ValueError(f"Unknown action: {action_name_value}") from exc


def validate_action_count(expected_count: int) -> None:
    actual_count = len(ACTION_NAMES)
    if expected_count != actual_count:
        raise ValueError(
            "Configured action token count does not match the simulator action set: "
            f"expected {expected_count}, found {actual_count}"
        )
