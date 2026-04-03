from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shlex
from typing import Sequence

import torch

from transformer_os.runtime.assistant import AssistantError, AssistantSidecar
from transformer_os.runtime.checkpoint import load_checkpoint_bundle
from transformer_os.runtime.io import (
    ByteActionTokenizer,
    fit_tokens_to_context,
    pad_token_batches,
    render_banner,
    render_step_result,
)
from transformer_os.runtime.shell import (
    ShellCommandResult,
    get_default_shell_tool_registry,
    render_last_step_explanation,
    run_shell_command,
    shell_help_text,
    shell_prompt,
)
from transformer_os.sim.actions import ACTION_NAMES
from transformer_os.sim.env import BootEnvironment
from transformer_os.sim.observe import build_prompt, summarize_state
from transformer_os.sim.state import BootState, ScenarioConfig


def _masked_action_choice(logits: torch.Tensor, action_token_ids: Sequence[int]) -> int:
    mask = torch.full_like(logits, torch.finfo(logits.dtype).min)
    action_tensor = torch.tensor(action_token_ids, dtype=torch.long, device=logits.device)
    mask[action_tensor] = logits[action_tensor]
    return int(torch.argmax(mask).item())


@dataclass(slots=True)
class RuntimeSession:
    env: BootEnvironment
    model: torch.nn.Module
    tokenizer: ByteActionTokenizer
    manifest: dict[str, object]
    device: torch.device
    history: list[str]
    assistant: AssistantSidecar | None = None
    past_key_values: object | None = None
    last_user_intent: str | None = None
    last_step_output: str = ""

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        manifest_path: str | Path | None,
        scenario: ScenarioConfig,
        device: str = "cpu",
        assistant: AssistantSidecar | None = None,
    ) -> "RuntimeSession":
        model, manifest = load_checkpoint_bundle(checkpoint_path, manifest_path=manifest_path, device=device)
        tokenizer = ByteActionTokenizer(model.config, tuple(manifest["action_names"]))
        env = BootEnvironment(scenario)
        session = cls(
            env=env,
            model=model,
            tokenizer=tokenizer,
            manifest=manifest,
            device=torch.device(device),
            history=[],
            assistant=assistant,
        )
        session.reset()
        return session

    @property
    def state(self) -> BootState:
        return self.env.state

    def reset(self) -> BootState:
        state = self.env.reset()
        self.history = []
        self.past_key_values = None
        self.last_user_intent = "reset"
        self.last_step_output = ""
        if self.assistant is not None:
            self.assistant.reset()
        self._append_history(
            "system: transformer-os runtime booted\n"
            f"state: {summarize_state(state)}\n"
        )
        return state

    def _append_history(self, text: str) -> None:
        self.history.append(text.rstrip())

    def _predict_action(self, user_intent: str) -> str:
        prompt_text = build_prompt(self.env.state.clone(), user_intent=user_intent)
        prompt_tokens = fit_tokens_to_context(
            self.tokenizer.encode_text(prompt_text, add_bos=True),
            self.tokenizer.config,
        )
        input_ids, attention_mask = pad_token_batches([prompt_tokens], self.tokenizer.config.pad_token_id)
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        with torch.inference_mode():
            output = self.model(input_ids, attention_mask=attention_mask, use_cache=True)
        self.past_key_values = output.past_key_values
        action_token = _masked_action_choice(output.logits[0, -1], self.tokenizer.action_token_ids)
        return self.tokenizer.action_name_from_token(action_token)

    def step_with_intent(self, user_intent: str) -> str:
        action_name = self._predict_action(user_intent)
        step_result = self.env.step(action_name)
        rendered = render_step_result(step_result)
        self._append_history(
            f"\nmodel_action: {action_name}\nresult: {step_result.info['summary']}\n"
        )
        self.last_user_intent = user_intent
        self.last_step_output = rendered
        return rendered

    def run_auto(
        self,
        steps: int,
        user_intent: str = "boot",
        until_shell_online: bool = False,
    ) -> list[str]:
        outputs: list[str] = []
        if self.env.state.completed or self.env.state.failure_reason is not None:
            return outputs
        if until_shell_online and self.env.state.shell_online:
            return outputs
        for _ in range(steps):
            outputs.append(self.step_with_intent(user_intent))
            if until_shell_online and self.env.state.shell_online:
                break
            if self.env.state.completed or self.env.state.failure_reason is not None:
                break
        return outputs

    def explain_last_step(self) -> str:
        return render_last_step_explanation(self.env.state, self.last_user_intent)


def run_boot_session(
    checkpoint_path: str | Path,
    manifest_path: str | Path | None,
    scenario: ScenarioConfig,
    device: str = "cpu",
    auto_steps: int = 0,
    interactive: bool = True,
    assistant: AssistantSidecar | None = None,
) -> int:
    session = RuntimeSession.from_checkpoint(
        checkpoint_path=checkpoint_path,
        manifest_path=manifest_path,
        scenario=scenario,
        device=device,
        assistant=assistant,
    )
    print(render_banner(session.manifest, session.env.state))

    if auto_steps:
        for output in session.run_auto(auto_steps):
            print(output)
        if not interactive:
            return 0

    if not interactive:
        return 0

    print("Meta commands: status, reset, auto N [intent], quit")
    if assistant is None:
        print("Toy shell commands appear after the runtime reaches shell_online.")
    else:
        print("Assistant sidecar can inspect state immediately; exact built-ins still work after shell_online.")
    while True:
        try:
            raw = input(shell_prompt(session.env.state)).strip()
        except EOFError:
            print()
            return 0
        if not raw:
            continue
        if raw in {"quit", "exit"}:
            return 0
        if raw == "help":
            if session.env.state.shell_online:
                print(shell_help_text())
            else:
                print("Type a free-form intent like 'boot' or 'bring shell online'.")
                print("Use 'auto 8 boot' to let the checkpoint drive several steps in a row.")
            continue
        if raw == "status":
            print(summarize_state(session.env.state))
            continue
        if raw == "reset":
            print("Session reset.")
            print(summarize_state(session.reset()))
            continue
        if raw.startswith("auto "):
            parts = shlex.split(raw)
            steps = int(parts[1])
            intent = " ".join(parts[2:]) if len(parts) > 2 else "boot"
            for output in session.run_auto(steps, user_intent=intent):
                print(output)
            continue
        if assistant is not None:
            _print_shell_result(_route_shell_input(session, raw))
            continue
        if session.env.state.shell_online:
            _print_shell_result(_route_shell_input(session, raw))
            continue

        print(session.step_with_intent(raw))


def runtime_action_names(manifest: dict[str, object]) -> tuple[str, ...]:
    action_names = tuple(manifest.get("action_names", ACTION_NAMES))
    return action_names


def _route_shell_input(session: RuntimeSession, command_line: str) -> ShellCommandResult:
    registry = get_default_shell_tool_registry()
    literal_result = registry.run_literal_command(session, command_line)
    if literal_result is not None:
        return literal_result
    if session.assistant is None:
        return run_shell_command(session, command_line)
    try:
        tool_call = session.assistant.decide(command_line, session.state, registry.tool_specs())
        shell_result = registry.run_tool_call(session, tool_call)
        session.assistant.record_result(command_line, tool_call, shell_result.output)
        return shell_result
    except AssistantError as exc:
        return ShellCommandResult(f"assistant error: {exc}")
    except RuntimeError as exc:
        return ShellCommandResult(f"runtime error: {exc}")


def _print_shell_result(shell_result: ShellCommandResult) -> None:
    if shell_result.clear_screen:
        print(shell_result.output, end="")
    elif shell_result.output:
        print(shell_result.output)
