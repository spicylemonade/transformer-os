from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


class StringEnum(str, Enum):
    pass


class BootPhase(StringEnum):
    PRE_KERNEL = "PRE_KERNEL"
    KERNEL_INIT = "KERNEL_INIT"
    USERSPACE = "USERSPACE"


class DeviceStatus(StringEnum):
    OFF = "OFF"
    PROBING = "PROBING"
    IRQ = "IRQ"
    UP = "UP"
    FAILED = "FAILED"


class ProcessStatus(StringEnum):
    NEW = "NEW"
    RUNNABLE = "RUNNABLE"
    RUNNING = "RUNNING"
    BLOCKED = "BLOCKED"
    EXITED = "EXITED"


DEVICE_NAMES: tuple[str, ...] = ("console", "disk", "timer", "net")
PROCESS_NAMES: tuple[str, ...] = ("init", "logger", "shell")


@dataclass(slots=True)
class PendingEvent:
    kind: str
    device: str
    due_tick: int
    surfaced: bool = False


@dataclass(slots=True)
class ProcessState:
    name: str
    status: ProcessStatus
    priority: int
    memory_pages: int
    progress: int = 0
    wait_ticks: int = 0
    last_scheduled_tick: int = -1


@dataclass(slots=True)
class ScenarioConfig:
    name: str
    max_ticks: int = 48
    total_memory_pages: int = 16
    boot_memory_target: int = 4
    userspace_memory_target: int = 8
    dirty_page_target: int = 3
    init_ticks_required: int = 2
    logger_ticks_required: int = 1
    shell_ticks_required: int = 2
    device_probe_delays: dict[str, int] = field(default_factory=lambda: {"console": 1, "disk": 2, "timer": 1, "net": 3})
    fragmented_pages_start: int = 1
    memory_pressure_pages: int = 2
    shell_requires_net: bool = False
    allowed_user_intents: tuple[str, ...] = ("boot", "stabilize", "bring shell online", "flush memory")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["allowed_user_intents"] = list(self.allowed_user_intents)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ScenarioConfig":
        data = dict(payload)
        intents = data.get("allowed_user_intents")
        if intents is not None:
            data["allowed_user_intents"] = tuple(intents)
        return cls(**data)


@dataclass(slots=True)
class BootState:
    scenario_name: str
    tick: int
    phase: BootPhase
    boot_stage: int
    devices: dict[str, DeviceStatus]
    pending_events: list[PendingEvent]
    processes: dict[str, ProcessState]
    total_memory_pages: int
    used_memory_pages: int
    dirty_pages: int
    fragmented_pages: int
    low_memory_mapped: bool
    heap_pages_mapped: int
    boot_memory_target: int
    userspace_memory_target: int
    memory_pressure_pages: int
    shell_requires_net: bool
    logger_ticks_required: int
    shell_ticks_required: int
    init_spawned: bool
    logger_spawned: bool
    shell_spawned: bool
    shell_online: bool
    terminal_mode: str
    terminal_buffer: list[str]
    last_action: str
    last_effect: str
    invalid_action_streak: int = 0
    completed: bool = False
    failure_reason: str | None = None

    def clone(self) -> "BootState":
        return replace(
            self,
            devices=dict(self.devices),
            pending_events=[replace(event) for event in self.pending_events],
            processes={name: replace(process) for name, process in self.processes.items()},
            terminal_buffer=list(self.terminal_buffer),
        )

    @property
    def free_memory_pages(self) -> int:
        return self.total_memory_pages - self.used_memory_pages

    @property
    def surfaced_interrupts(self) -> tuple[str, ...]:
        return tuple(sorted(event.device for event in self.pending_events if event.surfaced))

    @property
    def pages_needed_for_shell(self) -> int:
        if self.shell_spawned:
            return 0
        shell_pages = self.processes["shell"].memory_pages
        return max(0, shell_pages - self.free_memory_pages)

    @property
    def target_heap_pages(self) -> int:
        return max(1, self.userspace_memory_target - self.boot_memory_target)


@dataclass(slots=True)
class StepResult:
    state: BootState
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


def default_process_table() -> dict[str, ProcessState]:
    return {
        "init": ProcessState(name="init", status=ProcessStatus.NEW, priority=3, memory_pages=2),
        "logger": ProcessState(name="logger", status=ProcessStatus.NEW, priority=2, memory_pages=1),
        "shell": ProcessState(name="shell", status=ProcessStatus.NEW, priority=4, memory_pages=2),
    }


def initial_state_for_scenario(scenario: ScenarioConfig) -> BootState:
    return BootState(
        scenario_name=scenario.name,
        tick=0,
        phase=BootPhase.PRE_KERNEL,
        boot_stage=0,
        devices={name: DeviceStatus.OFF for name in DEVICE_NAMES},
        pending_events=[],
        processes=default_process_table(),
        total_memory_pages=scenario.total_memory_pages,
        used_memory_pages=0,
        dirty_pages=scenario.dirty_page_target,
        fragmented_pages=scenario.fragmented_pages_start,
        low_memory_mapped=False,
        heap_pages_mapped=0,
        boot_memory_target=scenario.boot_memory_target,
        userspace_memory_target=scenario.userspace_memory_target,
        memory_pressure_pages=scenario.memory_pressure_pages,
        shell_requires_net=scenario.shell_requires_net,
        logger_ticks_required=scenario.logger_ticks_required,
        shell_ticks_required=scenario.shell_ticks_required,
        init_spawned=False,
        logger_spawned=False,
        shell_spawned=False,
        shell_online=False,
        terminal_mode="boot-monitor",
        terminal_buffer=[f"[boot] Loaded scenario {scenario.name}"],
        last_action="reset",
        last_effect=f"Loaded scenario {scenario.name}",
    )


def load_scenario_config(path: str | Path) -> ScenarioConfig:
    scenario_path = Path(path)
    payload = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Scenario config {scenario_path} must deserialize to a mapping")
    return ScenarioConfig.from_dict(payload)
