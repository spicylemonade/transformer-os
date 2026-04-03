from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any, Iterator

from flask import Flask, Response, jsonify, render_template, request

from transformer_os.runtime.assistant import AssistantSidecar
from transformer_os.runtime.host import RuntimeSession, _route_shell_input
from transformer_os.runtime.io import render_banner
from transformer_os.runtime.shell import shell_prompt
from transformer_os.sim.observe import summarize_state
from transformer_os.sim.state import ScenarioConfig


_session: RuntimeSession | None = None
_action_log: deque[dict[str, Any]] = deque(maxlen=64)


def _record_step() -> None:
    if _session is None:
        return
    state = _session.state
    _action_log.append({
        "tick": state.tick,
        "action": state.last_action,
        "effect": state.last_effect,
        "phase": state.phase.value,
    })


def _iter_auto_steps(
    steps: int,
    intent: str,
    *,
    until_shell_online: bool = False,
) -> Iterator[str]:
    if _session is None:
        return
    if _session.state.completed or _session.state.failure_reason is not None:
        return
    if until_shell_online and _session.state.shell_online:
        return
    for _ in range(steps):
        output = _session.step_with_intent(intent)
        _record_step()
        yield output
        if until_shell_online and _session.state.shell_online:
            break
        if _session.state.completed or _session.state.failure_reason is not None:
            break


def _terminal_state_message() -> str:
    if _session is None:
        return ""
    state = _session.state
    if state.failure_reason is not None:
        return f"Machine is halted ({state.failure_reason}). Use `reset` to start over."
    if state.completed:
        return "Boot sequence is already complete. Use `reset` to reboot and watch it evolve again."
    return ""


def create_app(
    checkpoint_path: str | Path,
    manifest_path: str | Path | None,
    scenario: ScenarioConfig,
    device: str = "cpu",
    assistant: AssistantSidecar | None = None,
) -> Flask:
    global _session
    _action_log.clear()

    template_dir = str(Path(__file__).parent / "templates")
    app = Flask(__name__, template_folder=template_dir)

    _session = RuntimeSession.from_checkpoint(
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
        scenario=scenario,
        device=device,
        assistant=assistant,
    )

    @app.route("/")
    def index():
        return render_template("terminal.html")

    @app.route("/api/boot-banner")
    def boot_banner():
        if _session is None:
            return jsonify({"error": "no session"}), 500
        banner = render_banner(_session.manifest, _session.env.state)
        return jsonify({"banner": banner, "prompt": shell_prompt(_session.state)})

    @app.route("/api/state")
    def state():
        if _session is None:
            return jsonify({"error": "no session"}), 500
        return jsonify(_build_state_payload())

    @app.route("/api/auto-boot", methods=["POST"])
    def auto_boot():
        if _session is None:
            return jsonify({"error": "no session"}), 500
        body = request.get_json(silent=True) or {}
        steps = min(int(body.get("steps", 32)), 64)
        intent = str(body.get("intent", "boot"))

        def generate():
            for step_output in _iter_auto_steps(steps, intent, until_shell_online=True):
                payload = {
                    "type": "step",
                    "output": step_output,
                    "state": _build_state_payload(),
                }
                yield f"data: {json.dumps(payload)}\n\n"
                time.sleep(0.12)
            yield f"data: {json.dumps({'type': 'done', 'state': _build_state_payload()})}\n\n"

        return Response(generate(), mimetype="text/event-stream")

    @app.route("/api/command", methods=["POST"])
    def command():
        if _session is None:
            return jsonify({"error": "no session"}), 500
        body = request.get_json(silent=True) or {}
        raw = str(body.get("command", "")).strip()
        if not raw:
            return jsonify({"output": "", "state": _build_state_payload()})

        if raw == "status":
            output = summarize_state(_session.state)
        elif raw == "reset":
            _session.reset()
            _action_log.clear()
            output = "Session reset.\n" + summarize_state(_session.state)
        elif raw.startswith("auto "):
            import shlex as _shlex
            parts = _shlex.split(raw)
            steps = int(parts[1])
            intent = " ".join(parts[2:]) if len(parts) > 2 else "boot"
            outputs = list(_iter_auto_steps(steps, intent))
            output = "\n\n".join(outputs) if outputs else _terminal_state_message()
        elif _session.assistant is not None:
            result = _route_shell_input(_session, raw)
            output = result.output
        elif _session.state.shell_online:
            result = _route_shell_input(_session, raw)
            output = result.output
        else:
            output = _session.step_with_intent(raw)
            _record_step()

        return jsonify({"output": output, "prompt": shell_prompt(_session.state), "state": _build_state_payload()})

    return app


def _build_state_payload() -> dict[str, Any]:
    if _session is None:
        return {}
    state = _session.state
    return {
        "phase": state.phase.value,
        "tick": state.tick,
        "boot_stage": state.boot_stage,
        "shell_online": state.shell_online,
        "completed": state.completed,
        "failure_reason": state.failure_reason,
        "memory_used": state.used_memory_pages,
        "memory_total": state.total_memory_pages,
        "memory_free": state.free_memory_pages,
        "dirty_pages": state.dirty_pages,
        "fragmented_pages": state.fragmented_pages,
        "heap_pages": state.heap_pages_mapped,
        "low_memory_mapped": state.low_memory_mapped,
        "memory_pressure": state.memory_pressure_pages,
        "boot_memory_target": state.boot_memory_target,
        "userspace_memory_target": state.userspace_memory_target,
        "last_action": state.last_action,
        "last_effect": state.last_effect,
        "devices": {name: status.value for name, status in state.devices.items()},
        "processes": {
            name: {
                "status": proc.status.value,
                "progress": proc.progress,
                "priority": proc.priority,
                "memory_pages": proc.memory_pages,
            }
            for name, proc in state.processes.items()
        },
        "action_log": list(_action_log),
        "prompt": shell_prompt(state),
    }
