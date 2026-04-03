from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Protocol, Sequence

from transformer_os.runtime.assistant import (
    AssistantParameterSpec,
    AssistantToolCall,
    AssistantToolSpec,
)
from transformer_os.sim.observe import summarize_state as summarize_boot_state
from transformer_os.sim.state import BootState


@dataclass(frozen=True, slots=True)
class ShellCommandResult:
    output: str
    clear_screen: bool = False


class ShellRuntime(Protocol):
    @property
    def state(self) -> BootState:
        ...

    def step_with_intent(self, user_intent: str) -> str:
        ...

    def run_auto(
        self,
        steps: int,
        user_intent: str = "boot",
        until_shell_online: bool = False,
    ) -> list[str]:
        ...

    def explain_last_step(self) -> str:
        ...


@dataclass(frozen=True, slots=True)
class ShellTool:
    spec: AssistantToolSpec
    handler: Callable[[ShellRuntime, Mapping[str, object]], ShellCommandResult]
    aliases: tuple[str, ...] = ()


@dataclass(slots=True)
class StaticShellRuntime:
    state: BootState

    def step_with_intent(self, user_intent: str) -> str:
        raise RuntimeError("step_kernel requires a live runtime session")

    def run_auto(
        self,
        steps: int,
        user_intent: str = "boot",
        until_shell_online: bool = False,
    ) -> list[str]:
        raise RuntimeError("auto_boot requires a live runtime session")

    def explain_last_step(self) -> str:
        return render_last_step_explanation(self.state)


class ShellToolRegistry:
    def __init__(self, tools: Sequence[ShellTool]) -> None:
        self._tools = tuple(tools)
        self._tool_lookup = {tool.spec.name: tool for tool in self._tools}
        alias_lookup: dict[str, str] = {}
        literal_commands: list[str] = []
        for tool in self._tools:
            for alias in tool.aliases:
                alias_lookup[alias] = tool.spec.name
                literal_commands.append(alias)
        self._alias_lookup = alias_lookup
        self._literal_commands = tuple(literal_commands)

    def tool_specs(self) -> tuple[AssistantToolSpec, ...]:
        return tuple(tool.spec for tool in self._tools)

    def literal_commands(self) -> tuple[str, ...]:
        return self._literal_commands

    def canonical_name(self, literal_command: str) -> str | None:
        return self._alias_lookup.get(literal_command)

    def tool_description(self, tool_name: str) -> str:
        return self._tool_lookup[tool_name].spec.description

    def run_tool_call(self, runtime: ShellRuntime, tool_call: AssistantToolCall) -> ShellCommandResult:
        return self._tool_lookup[tool_call.tool].handler(runtime, tool_call.args)

    def run_literal_command(self, runtime: ShellRuntime, command_line: str) -> ShellCommandResult | None:
        command = command_line.strip()
        if not command:
            return ShellCommandResult("")
        tool_name = self._alias_lookup.get(command)
        if tool_name is None:
            return None
        return self.run_tool_call(runtime, AssistantToolCall(tool=tool_name, args={}))


def shell_prompt(state: BootState) -> str:
    if state.shell_online:
        return "tos:/# "
    return "transformer-os> "


def shell_help_text(registry: ShellToolRegistry | None = None) -> str:
    registry = get_default_shell_tool_registry() if registry is None else registry
    lines = ["Toy shell built-ins:"]
    for command in registry.literal_commands():
        tool_name = registry.canonical_name(command)
        if tool_name is None:
            continue
        lines.append(f"  {command:<8} {registry.tool_description(tool_name)}")
    lines.append("")
    lines.append("Assistant mode can map natural language onto the same grounded tool set.")
    return "\n".join(lines)


def run_shell_command(target: BootState | ShellRuntime, command_line: str) -> ShellCommandResult:
    runtime = _coerce_runtime(target)
    registry = get_default_shell_tool_registry()
    result = registry.run_literal_command(runtime, command_line)
    if result is not None:
        return result
    command = command_line.strip()
    if not command:
        return ShellCommandResult("")
    return ShellCommandResult(f"{command}: command not found")


def render_devices(state: BootState) -> str:
    lines = ["DEVICE  STATUS"]
    for name in sorted(state.devices):
        lines.append(f"{name:<7} {state.devices[name].value}")
    return "\n".join(lines)


def render_process_table(state: BootState) -> str:
    lines = ["PIDLIKE  STATUS     PAGES  PROGRESS  WAIT"]
    for name in ("init", "logger", "shell"):
        process = state.processes[name]
        lines.append(
            f"{name:<7} {process.status.value:<10} "
            f"{process.memory_pages:<5} {process.progress:<8} {process.wait_ticks}"
        )
    return "\n".join(lines)


def render_memory(state: BootState) -> str:
    return (
        f"mem used={state.used_memory_pages} total={state.total_memory_pages} free={state.free_memory_pages}\n"
        f"heap={state.heap_pages_mapped}/{state.target_heap_pages} "
        f"boot_target={state.boot_memory_target} userspace_target={state.userspace_memory_target}\n"
        f"dirty={state.dirty_pages} frag={state.fragmented_pages} "
        f"pressure={state.memory_pressure_pages} shell_gap={state.pages_needed_for_shell}"
    )


def render_disk(state: BootState) -> str:
    disk_status = state.devices["disk"].value
    irq_pending = "yes" if "disk" in state.surfaced_interrupts else "no"
    return (
        f"disk status={disk_status} irq_pending={irq_pending}\n"
        f"dirty_pages={state.dirty_pages} fragmented={state.fragmented_pages} "
        f"bootlog_entries={len(state.terminal_buffer)}\n"
        "note=no real filesystem or block payloads are modeled; disk is only a toy device endpoint"
    )


def render_resource_list(state: BootState) -> str:
    devices = ", ".join(sorted(state.devices))
    processes = ", ".join(sorted(state.processes))
    return (
        "resources\n"
        f"state   phase={state.phase.value} tick={state.tick} last_action={state.last_action}\n"
        f"memory  used={state.used_memory_pages}/{state.total_memory_pages} pressure={state.memory_pressure_pages}\n"
        f"devices {devices}\n"
        f"procs   {processes}\n"
        f"bootlog lines={len(state.terminal_buffer)}\n"
        "caps    no real filesystem; queries are grounded in simulator state"
    )


def render_capability(topic: str) -> str:
    capability_text = {
        "filesystem": (
            "filesystem unavailable: this prototype has no real directories or files. "
            "`ls` can only list simulator resources."
        ),
        "disk": (
            "disk capability: the simulator tracks disk device bring-up, interrupts, and coarse pressure, "
            "but not block contents or a filesystem tree."
        ),
        "memory": (
            "memory capability: the simulator exposes used/free pages, heap growth, dirty pages, fragmentation, "
            "and pressure counters."
        ),
        "processes": (
            "process capability: the simulator tracks init, logger, and shell with status, progress, pages, "
            "and wait time."
        ),
        "shell": (
            "shell capability: the runtime can inspect simulator state, explain the last kernel step, "
            "and request more kernel actions through safe helper tools."
        ),
        "network": (
            "network capability: the simulator only models net device bring-up and whether shell availability "
            "depends on networking."
        ),
        "kernel": (
            "kernel capability: the checkpoint decides boot, memory, and scheduling actions; the assistant sidecar "
            "only chooses grounded shell tools."
        ),
    }
    return capability_text[topic]


def render_last_step_explanation(state: BootState, last_intent: str | None = None) -> str:
    intent_text = last_intent or "unknown"
    return (
        f"last_intent={intent_text}\n"
        f"last_action={state.last_action}\n"
        f"last_effect={state.last_effect}\n"
        f"phase={state.phase.value} tick={state.tick} shell_online={state.shell_online}"
    )


def get_default_shell_tool_registry() -> ShellToolRegistry:
    global _DEFAULT_TOOL_REGISTRY
    if _DEFAULT_TOOL_REGISTRY is None:
        _DEFAULT_TOOL_REGISTRY = ShellToolRegistry(
            (
                ShellTool(
                    spec=AssistantToolSpec("show_help", "Show shell help and available literal commands."),
                    handler=_run_show_help,
                    aliases=("help",),
                ),
                ShellTool(
                    spec=AssistantToolSpec("show_bootlog", "Print the boot and shell log buffer."),
                    handler=_run_show_bootlog,
                    aliases=("bootlog",),
                ),
                ShellTool(
                    spec=AssistantToolSpec("show_devices", "Print device status for console, disk, timer, and net."),
                    handler=_run_show_devices,
                    aliases=("devices",),
                ),
                ShellTool(
                    spec=AssistantToolSpec(
                        "show_processes",
                        "Print the process table and show what is currently running.",
                    ),
                    handler=_run_show_processes,
                    aliases=("ps",),
                ),
                ShellTool(
                    spec=AssistantToolSpec("show_memory", "Print memory counters and pressure information."),
                    handler=_run_show_memory,
                    aliases=("mem",),
                ),
                ShellTool(
                    spec=AssistantToolSpec("show_disk", "Describe the toy disk device and disk-related limits."),
                    handler=_run_show_disk,
                    aliases=("disk",),
                ),
                ShellTool(
                    spec=AssistantToolSpec(
                        "list_resources",
                        "List the top-level simulator resources currently available, similar to ls.",
                    ),
                    handler=_run_list_resources,
                    aliases=("ls",),
                ),
                ShellTool(
                    spec=AssistantToolSpec("summarize_state", "Summarize the current machine state."),
                    handler=_run_summarize_state,
                ),
                ShellTool(
                    spec=AssistantToolSpec(
                        "describe_capability",
                        "Explain what a subsystem can and cannot do in this prototype.",
                        parameters=(
                            AssistantParameterSpec(
                                name="topic",
                                kind="string",
                                description="Subsystem to describe.",
                                required=True,
                                allowed_values=(
                                    "filesystem",
                                    "disk",
                                    "memory",
                                    "processes",
                                    "shell",
                                    "network",
                                    "kernel",
                                ),
                            ),
                        ),
                    ),
                    handler=_run_describe_capability,
                ),
                ShellTool(
                    spec=AssistantToolSpec("clear_screen", "Clear the terminal view."),
                    handler=_run_clear_screen,
                    aliases=("clear",),
                ),
                ShellTool(
                    spec=AssistantToolSpec(
                        "step_kernel",
                        "Request a single additional kernel decision using a user intent string.",
                        parameters=(
                            AssistantParameterSpec(
                                name="intent",
                                kind="string",
                                description="High-level goal for the next kernel step.",
                                required=True,
                            ),
                        ),
                    ),
                    handler=_run_step_kernel,
                ),
                ShellTool(
                    spec=AssistantToolSpec(
                        "auto_boot",
                        "Run multiple kernel steps while preserving the current session.",
                        parameters=(
                            AssistantParameterSpec(
                                name="steps",
                                kind="integer",
                                description="Maximum number of steps to run.",
                                required=False,
                                default=4,
                                minimum=1,
                                maximum=16,
                            ),
                            AssistantParameterSpec(
                                name="intent",
                                kind="string",
                                description="Intent string passed to each kernel step.",
                                required=False,
                                default="boot",
                            ),
                            AssistantParameterSpec(
                                name="until_shell_online",
                                kind="boolean",
                                description="Stop early once the shell is online.",
                                required=False,
                                default=False,
                            ),
                        ),
                    ),
                    handler=_run_auto_boot,
                ),
                ShellTool(
                    spec=AssistantToolSpec("explain_last_step", "Explain the most recent kernel action and effect."),
                    handler=_run_explain_last_step,
                ),
            )
        )
    return _DEFAULT_TOOL_REGISTRY


def _coerce_runtime(target: BootState | ShellRuntime) -> ShellRuntime:
    if isinstance(target, BootState):
        return StaticShellRuntime(target)
    return target


def _run_show_help(runtime: ShellRuntime, args: Mapping[str, object]) -> ShellCommandResult:
    return ShellCommandResult(shell_help_text(get_default_shell_tool_registry()))


def _run_show_bootlog(runtime: ShellRuntime, args: Mapping[str, object]) -> ShellCommandResult:
    return ShellCommandResult("\n".join(runtime.state.terminal_buffer))


def _run_show_devices(runtime: ShellRuntime, args: Mapping[str, object]) -> ShellCommandResult:
    return ShellCommandResult(render_devices(runtime.state))


def _run_show_processes(runtime: ShellRuntime, args: Mapping[str, object]) -> ShellCommandResult:
    return ShellCommandResult(render_process_table(runtime.state))


def _run_show_memory(runtime: ShellRuntime, args: Mapping[str, object]) -> ShellCommandResult:
    return ShellCommandResult(render_memory(runtime.state))


def _run_show_disk(runtime: ShellRuntime, args: Mapping[str, object]) -> ShellCommandResult:
    return ShellCommandResult(render_disk(runtime.state))


def _run_list_resources(runtime: ShellRuntime, args: Mapping[str, object]) -> ShellCommandResult:
    return ShellCommandResult(render_resource_list(runtime.state))


def _run_summarize_state(runtime: ShellRuntime, args: Mapping[str, object]) -> ShellCommandResult:
    return ShellCommandResult(summarize_boot_state(runtime.state))


def _run_describe_capability(runtime: ShellRuntime, args: Mapping[str, object]) -> ShellCommandResult:
    return ShellCommandResult(render_capability(str(args["topic"])))


def _run_clear_screen(runtime: ShellRuntime, args: Mapping[str, object]) -> ShellCommandResult:
    return ShellCommandResult("\033[2J\033[H", clear_screen=True)


def _run_step_kernel(runtime: ShellRuntime, args: Mapping[str, object]) -> ShellCommandResult:
    return ShellCommandResult(runtime.step_with_intent(str(args["intent"])))


def _run_auto_boot(runtime: ShellRuntime, args: Mapping[str, object]) -> ShellCommandResult:
    outputs = runtime.run_auto(
        int(args["steps"]),
        user_intent=str(args["intent"]),
        until_shell_online=bool(args["until_shell_online"]),
    )
    return ShellCommandResult("\n\n".join(outputs))


def _run_explain_last_step(runtime: ShellRuntime, args: Mapping[str, object]) -> ShellCommandResult:
    return ShellCommandResult(runtime.explain_last_step())


_DEFAULT_TOOL_REGISTRY: ShellToolRegistry | None = None
TOY_SHELL_COMMANDS: tuple[str, ...] = get_default_shell_tool_registry().literal_commands()
