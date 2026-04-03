from __future__ import annotations

from dataclasses import replace

from transformer_os.sim.state import (
    BootPhase,
    BootState,
    DeviceStatus,
    PendingEvent,
    ProcessState,
    ProcessStatus,
    ScenarioConfig,
    StepResult,
    initial_state_for_scenario,
)


PHASE_SCORE = {
    BootPhase.PRE_KERNEL: 0.0,
    BootPhase.KERNEL_INIT: 4.0,
    BootPhase.USERSPACE: 8.0,
}
TERMINAL_BUFFER_LIMIT = 24


class BootEnvironment:
    def __init__(self, scenario: ScenarioConfig) -> None:
        self.scenario = scenario
        self.state = initial_state_for_scenario(scenario)

    def reset(self) -> BootState:
        self.state = initial_state_for_scenario(self.scenario)
        return self.state.clone()

    def step(self, action_name: str) -> StepResult:
        if self.state.completed or self.state.failure_reason is not None:
            return StepResult(
                state=self.state.clone(),
                reward=0.0,
                terminated=True,
                truncated=False,
                info={"reason": "environment_already_done"},
            )

        state = self.state.clone()
        before_score = self._progress_score(state)
        state.last_action = action_name
        action_valid = self._apply_action(state, action_name)
        self._advance_time(state, action_name)
        after_score = self._progress_score(state)

        reward = (after_score - before_score) - 0.05
        if not action_valid:
            reward -= 0.35
        if state.completed:
            reward += 5.0
        if state.failure_reason is not None:
            reward -= 3.0
        reward += self._targeted_reward_adjustment(state, action_name, action_valid)

        truncated = False
        if state.tick >= self.scenario.max_ticks and not state.completed and state.failure_reason is None:
            truncated = True
            state.failure_reason = "timeout"
            state.last_effect = "Episode timed out before the shell came online."
            reward -= 2.0
        self._sync_terminal_state(state)

        terminated = state.completed or state.failure_reason is not None
        info = {
            "success": state.completed,
            "action_valid": action_valid,
            "failure_reason": state.failure_reason,
            "summary": state.last_effect,
            "phase": state.phase.value,
        }
        self.state = state
        return StepResult(
            state=state.clone(),
            reward=float(reward),
            terminated=terminated and not truncated,
            truncated=truncated,
            info=info,
        )

    def _progress_score(self, state: BootState) -> float:
        device_score = sum(0.75 for status in state.devices.values() if status == DeviceStatus.UP)
        surfaced_irq_score = 0.2 * len(state.surfaced_interrupts)
        network_score = 0.0
        if state.shell_requires_net:
            net_status = state.devices["net"]
            if net_status == DeviceStatus.PROBING:
                network_score += 0.2
            elif net_status == DeviceStatus.IRQ:
                network_score += 0.45
            elif net_status == DeviceStatus.UP:
                network_score += 1.0
        process_score = 0.0
        for process in state.processes.values():
            process_score += 0.2 * process.progress
            if process.status in {ProcessStatus.RUNNABLE, ProcessStatus.RUNNING, ProcessStatus.BLOCKED}:
                process_score += 0.5
        if state.init_spawned:
            process_score += 0.75
        if state.logger_spawned:
            process_score += 0.4
        if state.shell_spawned:
            process_score += 0.9
        if state.low_memory_mapped:
            process_score += 1.0
        if state.shell_online:
            process_score += 2.0
        memory_score = 0.25 * state.heap_pages_mapped - 0.2 * state.fragmented_pages - 0.15 * state.dirty_pages
        if state.free_memory_pages >= state.memory_pressure_pages:
            memory_score += 0.25
        else:
            memory_score -= 0.25 * (state.memory_pressure_pages - state.free_memory_pages)
        if not state.shell_spawned:
            memory_score -= 0.15 * state.pages_needed_for_shell
        return (
            PHASE_SCORE[state.phase]
            + device_score
            + surfaced_irq_score
            + network_score
            + process_score
            + memory_score
        )

    def _targeted_reward_adjustment(
        self,
        state: BootState,
        action_name: str,
        action_valid: bool,
    ) -> float:
        bonus = 0.0
        if state.shell_requires_net and action_valid and action_name == "probe_net":
            bonus += 0.15
        if state.shell_requires_net and action_valid and action_name == "ack_net_irq":
            bonus += 0.45
        if state.free_memory_pages < state.memory_pressure_pages and action_valid:
            if action_name in {"compact_memory", "flush_dirty_pages", "free_caches"}:
                bonus += 0.25
        if not action_valid and action_name == "spawn_shell":
            bonus -= 0.45
            if state.pages_needed_for_shell > 0:
                bonus -= 0.2
        if not action_valid and action_name == "spawn_logger":
            bonus -= 0.2
        return bonus

    def _apply_action(self, state: BootState, action_name: str) -> bool:
        if action_name == "map_low_memory":
            return self._map_low_memory(state)
        if action_name == "map_heap":
            return self._map_heap(state)
        if action_name == "probe_console":
            return self._probe_device(state, "console")
        if action_name == "probe_disk":
            return self._probe_device(state, "disk")
        if action_name == "probe_timer":
            return self._probe_device(state, "timer")
        if action_name == "probe_net":
            return self._probe_device(state, "net")
        if action_name == "poll_devices":
            return self._poll_devices(state)
        if action_name == "ack_console_irq":
            return self._ack_irq(state, "console")
        if action_name == "ack_disk_irq":
            return self._ack_irq(state, "disk")
        if action_name == "ack_timer_irq":
            return self._ack_irq(state, "timer")
        if action_name == "ack_net_irq":
            return self._ack_irq(state, "net")
        if action_name == "advance_boot":
            return self._advance_boot(state)
        if action_name == "spawn_init":
            return self._spawn_process(state, "init")
        if action_name == "spawn_logger":
            return self._spawn_process(state, "logger")
        if action_name == "spawn_shell":
            return self._spawn_process(state, "shell")
        if action_name == "schedule_init":
            return self._schedule_process(state, "init")
        if action_name == "schedule_logger":
            return self._schedule_process(state, "logger")
        if action_name == "schedule_shell":
            return self._schedule_process(state, "shell")
        if action_name == "userspace_tick":
            return self._userspace_tick(state)
        if action_name == "flush_dirty_pages":
            return self._flush_dirty_pages(state)
        if action_name == "free_caches":
            return self._free_caches(state)
        if action_name == "compact_memory":
            return self._compact_memory(state)
        if action_name == "yield_cpu":
            state.last_effect = "Yielded the CPU without scheduling new work."
            state.invalid_action_streak = 0
            return True
        if action_name == "noop":
            state.last_effect = "No-op."
            state.invalid_action_streak += 1
            return True
        state.last_effect = f"Unknown action {action_name}."
        state.invalid_action_streak += 1
        return False

    def _map_low_memory(self, state: BootState) -> bool:
        if state.low_memory_mapped:
            return self._invalid(state, "Low memory is already mapped.")
        if state.free_memory_pages < state.boot_memory_target:
            return self._invalid(state, "Not enough free pages to map early boot memory.")
        state.low_memory_mapped = True
        state.used_memory_pages += state.boot_memory_target
        state.boot_stage = max(state.boot_stage, 1)
        state.fragmented_pages = max(0, state.fragmented_pages - 1)
        state.last_effect = "Mapped low memory for the boot path."
        state.invalid_action_streak = 0
        return True

    def _map_heap(self, state: BootState) -> bool:
        if state.heap_pages_mapped >= state.target_heap_pages:
            return self._invalid(state, "Heap target is already satisfied.")
        if state.free_memory_pages <= 0:
            return self._invalid(state, "No free memory pages remain for the heap.")
        state.heap_pages_mapped += 1
        state.used_memory_pages += 1
        state.last_effect = "Mapped one additional heap page."
        state.invalid_action_streak = 0
        return True

    def _probe_device(self, state: BootState, device_name: str) -> bool:
        status = state.devices[device_name]
        if status in {DeviceStatus.PROBING, DeviceStatus.IRQ, DeviceStatus.UP}:
            return self._invalid(state, f"{device_name} is already in flight or online.")
        delay = self.scenario.device_probe_delays.get(device_name, 1)
        state.devices[device_name] = DeviceStatus.PROBING
        state.pending_events.append(
            PendingEvent(kind="device_ready", device=device_name, due_tick=state.tick + delay)
        )
        state.last_effect = f"Started probing {device_name}; completion expected at tick {state.tick + delay}."
        state.invalid_action_streak = 0
        return True

    def _poll_devices(self, state: BootState) -> bool:
        surfaced = 0
        for event in state.pending_events:
            if event.due_tick <= state.tick and not event.surfaced:
                event.surfaced = True
                state.devices[event.device] = DeviceStatus.IRQ
                surfaced += 1
        if surfaced == 0:
            state.last_effect = "Polled devices; no new interrupts were ready."
        else:
            state.last_effect = f"Polled devices; surfaced {surfaced} interrupt(s)."
            state.invalid_action_streak = 0
        return True

    def _ack_irq(self, state: BootState, device_name: str) -> bool:
        matched_event = next(
            (event for event in state.pending_events if event.device == device_name and event.surfaced),
            None,
        )
        if matched_event is None:
            return self._invalid(state, f"No pending interrupt for {device_name}.")
        state.pending_events.remove(matched_event)
        state.devices[device_name] = DeviceStatus.UP
        state.boot_stage = max(state.boot_stage, 2 if device_name == "timer" else state.boot_stage)
        state.last_effect = f"Acknowledged {device_name}; device is now online."
        state.invalid_action_streak = 0
        return True

    def _advance_boot(self, state: BootState) -> bool:
        if state.phase == BootPhase.PRE_KERNEL:
            if not state.low_memory_mapped or state.devices["timer"] != DeviceStatus.UP:
                return self._invalid(state, "Need low memory and timer online before entering kernel init.")
            state.phase = BootPhase.KERNEL_INIT
            state.boot_stage = max(state.boot_stage, 2)
            state.last_effect = "Entered kernel init."
            state.invalid_action_streak = 0
            return True

        if state.phase == BootPhase.KERNEL_INIT:
            network_ok = True if not state.shell_requires_net else state.devices["net"] == DeviceStatus.UP
            if not (
                state.init_spawned
                and state.processes["init"].progress >= self.scenario.init_ticks_required
                and state.devices["console"] == DeviceStatus.UP
                and state.devices["disk"] == DeviceStatus.UP
                and network_ok
            ):
                return self._invalid(state, "Kernel prerequisites are incomplete for the userspace jump.")
            state.phase = BootPhase.USERSPACE
            state.boot_stage = max(state.boot_stage, 4)
            state.last_effect = "Jumped to userspace."
            state.invalid_action_streak = 0
            return True

        if state.phase == BootPhase.USERSPACE:
            if state.shell_online:
                state.last_effect = "Userspace is already stable."
                state.invalid_action_streak = 0
                return True
            return self._invalid(state, "Userspace still needs the shell to come online.")

        return self._invalid(state, "Cannot advance boot from the current phase.")

    def _spawn_process(self, state: BootState, process_name: str) -> bool:
        process = state.processes[process_name]
        if process.status != ProcessStatus.NEW:
            return self._invalid(state, f"{process_name} has already been spawned.")
        if process_name == "init":
            if state.phase != BootPhase.KERNEL_INIT or state.devices["timer"] != DeviceStatus.UP:
                return self._invalid(state, "init requires kernel init and an online timer.")
        if process_name == "logger":
            if not state.init_spawned or state.processes["init"].progress < 1:
                return self._invalid(state, "logger requires init to have started.")
        if process_name == "shell":
            network_ok = True if not state.shell_requires_net else state.devices["net"] == DeviceStatus.UP
            if state.devices["console"] != DeviceStatus.UP or not network_ok:
                return self._invalid(state, "shell requires the console and required network state.")
            if state.processes["init"].progress < self.scenario.init_ticks_required:
                return self._invalid(state, "shell requires init to finish enough setup work.")
        if state.free_memory_pages < process.memory_pages:
            return self._invalid(state, f"Not enough pages to spawn {process_name}.")

        state.used_memory_pages += process.memory_pages
        state.processes[process_name] = replace(process, status=ProcessStatus.RUNNABLE)
        if process_name == "init":
            state.init_spawned = True
            state.boot_stage = max(state.boot_stage, 3)
        elif process_name == "logger":
            state.logger_spawned = True
        elif process_name == "shell":
            state.shell_spawned = True
        state.last_effect = f"Spawned {process_name}."
        state.invalid_action_streak = 0
        return True

    def _schedule_process(self, state: BootState, process_name: str) -> bool:
        process = state.processes[process_name]
        if process.status not in {ProcessStatus.RUNNABLE, ProcessStatus.RUNNING}:
            return self._invalid(state, f"{process_name} is not runnable.")
        for other_name, other_process in state.processes.items():
            if other_name != process_name and other_process.status == ProcessStatus.RUNNING:
                state.processes[other_name] = replace(other_process, status=ProcessStatus.RUNNABLE)
        updated = replace(
            process,
            status=ProcessStatus.RUNNING,
            progress=process.progress + 1,
            last_scheduled_tick=state.tick,
        )
        state.processes[process_name] = updated

        if process_name == "init":
            state.dirty_pages += 1
            if updated.progress >= self.scenario.init_ticks_required:
                state.boot_stage = max(state.boot_stage, 4)
        elif process_name == "logger":
            state.dirty_pages = max(0, state.dirty_pages - 1)
        elif process_name == "shell":
            state.dirty_pages += 1
            if state.phase == BootPhase.USERSPACE and updated.progress >= state.shell_ticks_required:
                state.shell_online = True
        state.last_effect = f"Scheduled {process_name} for one tick."
        state.invalid_action_streak = 0
        return True

    def _userspace_tick(self, state: BootState) -> bool:
        if state.phase != BootPhase.USERSPACE:
            return self._invalid(state, "userspace_tick only matters after the userspace jump.")
        if not state.shell_spawned:
            return self._invalid(state, "userspace_tick needs a shell process.")
        shell = state.processes["shell"]
        if shell.progress >= state.shell_ticks_required and state.devices["console"] == DeviceStatus.UP:
            state.shell_online = True
            state.last_effect = "Userspace session responded successfully."
            state.invalid_action_streak = 0
            return True
        state.last_effect = "Userspace tick ran, but the shell is not ready yet."
        state.invalid_action_streak += 1
        return True

    def _flush_dirty_pages(self, state: BootState) -> bool:
        if state.devices["disk"] != DeviceStatus.UP:
            return self._invalid(state, "Disk must be online before dirty pages can be flushed.")
        if state.dirty_pages == 0:
            return self._invalid(state, "There are no dirty pages to flush.")
        state.dirty_pages = max(0, state.dirty_pages - 2)
        state.last_effect = "Flushed dirty pages to disk."
        state.invalid_action_streak = 0
        return True

    def _free_caches(self, state: BootState) -> bool:
        if state.heap_pages_mapped == 0:
            return self._invalid(state, "There are no cache pages to free.")
        state.heap_pages_mapped -= 1
        state.used_memory_pages = max(state.boot_memory_target, state.used_memory_pages - 1)
        state.dirty_pages = max(0, state.dirty_pages - 1)
        state.last_effect = "Freed one cache page."
        state.invalid_action_streak = 0
        return True

    def _compact_memory(self, state: BootState) -> bool:
        if state.fragmented_pages == 0:
            return self._invalid(state, "Memory is already fully compacted.")
        state.fragmented_pages = max(0, state.fragmented_pages - 1)
        state.last_effect = "Compacted memory to reduce fragmentation."
        state.invalid_action_streak = 0
        return True

    def _advance_time(self, state: BootState, scheduled_action: str) -> None:
        state.tick += 1
        if state.tick % 4 == 0 and state.phase != BootPhase.PRE_KERNEL:
            state.fragmented_pages = min(state.total_memory_pages // 2, state.fragmented_pages + 1)
        if state.tick % 5 == 0 and state.phase == BootPhase.USERSPACE:
            state.dirty_pages += 1

        for name, process in list(state.processes.items()):
            if process.status == ProcessStatus.RUNNING:
                state.processes[name] = replace(process, status=ProcessStatus.RUNNABLE)
            elif process.status == ProcessStatus.RUNNABLE and scheduled_action != f"schedule_{name}":
                state.processes[name] = replace(process, wait_ticks=process.wait_ticks + 1)

        if state.invalid_action_streak >= 6:
            state.failure_reason = "stalled"
            state.last_effect = "Machine stalled after too many invalid actions."

        required_devices_up = (
            state.devices["console"] == DeviceStatus.UP
            and state.devices["disk"] == DeviceStatus.UP
            and state.devices["timer"] == DeviceStatus.UP
            and (state.devices["net"] == DeviceStatus.UP or not state.shell_requires_net)
        )
        shell_ready = (
            state.phase == BootPhase.USERSPACE
            and state.shell_spawned
            and state.processes["shell"].progress >= state.shell_ticks_required
            and state.shell_online
        )
        if required_devices_up and shell_ready:
            state.completed = True
            state.last_effect = "Shell online; the transformer OS booted successfully."

    def _sync_terminal_state(self, state: BootState) -> None:
        self._append_terminal_line(
            state,
            f"[{state.tick:02d}|{state.phase.value}] {state.last_effect}",
        )
        next_mode = "toy-shell" if state.shell_online else "boot-monitor"
        if next_mode != state.terminal_mode:
            state.terminal_mode = next_mode
            if next_mode == "toy-shell":
                self._append_terminal_line(state, "[shell] toy terminal is ready.")

    def _append_terminal_line(self, state: BootState, line: str) -> None:
        if not line:
            return
        if state.terminal_buffer and state.terminal_buffer[-1] == line:
            return
        state.terminal_buffer.append(line)
        if len(state.terminal_buffer) > TERMINAL_BUFFER_LIMIT:
            state.terminal_buffer = state.terminal_buffer[-TERMINAL_BUFFER_LIMIT:]

    def _invalid(self, state: BootState, message: str) -> bool:
        state.last_effect = message
        state.invalid_action_streak += 1
        return False
