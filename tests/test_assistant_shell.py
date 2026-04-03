from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from transformer_os.eval.baselines import scripted_policy
from transformer_os.runtime.assistant import AssistantSidecar, AssistantValidationError, FakeAssistantProvider
from transformer_os.runtime.host import _route_shell_input
from transformer_os.runtime.shell import get_default_shell_tool_registry
from transformer_os.sim.env import BootEnvironment
from transformer_os.sim.state import BootState, load_scenario_config


def _boot_to_shell() -> BootState:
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


@dataclass(slots=True)
class FakeSession:
    state: BootState
    assistant: AssistantSidecar | None = None
    step_calls: list[str] = field(default_factory=list)
    auto_calls: list[tuple[int, str, bool]] = field(default_factory=list)

    def step_with_intent(self, user_intent: str) -> str:
        self.step_calls.append(user_intent)
        self.state.last_action = "step_kernel"
        self.state.last_effect = f"intent={user_intent}"
        return f"step:{user_intent}"

    def run_auto(
        self,
        steps: int,
        user_intent: str = "boot",
        until_shell_online: bool = False,
    ) -> list[str]:
        self.auto_calls.append((steps, user_intent, until_shell_online))
        self.state.last_action = "auto_boot"
        self.state.last_effect = f"steps={steps} intent={user_intent}"
        return [f"auto:{steps}:{user_intent}:{until_shell_online}"]

    def explain_last_step(self) -> str:
        return f"explained {self.state.last_action}"


def test_assistant_routes_paraphrase_to_memory_view() -> None:
    state = _boot_to_shell().clone()
    assistant = AssistantSidecar(
        FakeAssistantProvider(
            responses={
                "show me memory pressure right now": '{"tool":"show_memory","args":{}}',
            }
        )
    )
    session = FakeSession(state=state, assistant=assistant)

    result = _route_shell_input(session, "show me memory pressure right now")

    assert "mem used=" in result.output
    assert assistant.history[-1].tool_name == "show_memory"


def test_assistant_can_explain_missing_filesystem() -> None:
    state = _boot_to_shell().clone()
    assistant = AssistantSidecar(
        FakeAssistantProvider(
            responses={
                "can you ls the filesystem for me": (
                    '{"tool":"describe_capability","args":{"topic":"filesystem"}}'
                ),
            }
        )
    )
    session = FakeSession(state=state, assistant=assistant)

    result = _route_shell_input(session, "can you ls the filesystem for me")

    assert "filesystem unavailable" in result.output
    assert "no real directories or files" in result.output


def test_assistant_can_trigger_safe_runtime_ops() -> None:
    state = _boot_to_shell().clone()
    assistant = AssistantSidecar(
        FakeAssistantProvider(
            responses={
                "boot until the shell is ready": (
                    '{"tool":"auto_boot","args":{"steps":3,"intent":"bring shell online","until_shell_online":true}}'
                ),
            }
        )
    )
    session = FakeSession(state=state, assistant=assistant)

    result = _route_shell_input(session, "boot until the shell is ready")

    assert session.auto_calls == [(3, "bring shell online", True)]
    assert "auto:3:bring shell online:True" in result.output


def test_exact_builtin_bypasses_assistant_routing() -> None:
    state = _boot_to_shell().clone()
    assistant = AssistantSidecar(FakeAssistantProvider())
    session = FakeSession(state=state, assistant=assistant)

    result = _route_shell_input(session, "mem")

    assert "mem used=" in result.output
    assert assistant.history == []


def test_invalid_tool_call_is_rejected() -> None:
    state = _boot_to_shell().clone()
    assistant = AssistantSidecar(
        FakeAssistantProvider(
            responses={
                "go too far": '{"tool":"auto_boot","args":{"steps":99}}',
            }
        )
    )

    with pytest.raises(AssistantValidationError):
        assistant.decide("go too far", state, get_default_shell_tool_registry().tool_specs())


def test_zero_arg_tool_drops_spurious_model_args() -> None:
    state = _boot_to_shell().clone()
    assistant = AssistantSidecar(
        FakeAssistantProvider(
            responses={
                "show me memory pressure": '{"tool":"show_memory","args":{"pressure":"high"}}',
            }
        )
    )

    tool_call = assistant.decide("show me memory pressure", state, get_default_shell_tool_registry().tool_specs())

    assert tool_call.tool == "show_memory"
    assert tool_call.args == {}


def test_assistant_retries_once_after_validation_error() -> None:
    state = _boot_to_shell().clone()
    responses = iter(
        (
            '{"tool":"totally_fake_nonexistent_tool","args":{}}',
            '{"tool":"auto_boot","args":{"steps":2,"intent":"boot","until_shell_online":false}}',
        )
    )

    def responder(request):
        return next(responses)

    assistant = AssistantSidecar(FakeAssistantProvider(responder=responder), max_retries=1)

    tool_call = assistant.decide("show me memory pressure", state, get_default_shell_tool_registry().tool_specs())

    assert tool_call.tool == "auto_boot"
    assert tool_call.args == {"steps": 2, "intent": "boot", "until_shell_online": False}
