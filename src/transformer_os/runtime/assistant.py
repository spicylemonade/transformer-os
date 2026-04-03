from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Callable, Mapping, Protocol, Sequence

import torch

from transformer_os.sim.state import BootState


_UNSET = object()


class AssistantError(RuntimeError):
    """Base error raised by the assistant sidecar."""


class AssistantDependencyError(AssistantError):
    """Raised when optional assistant dependencies are unavailable."""


class AssistantValidationError(AssistantError):
    """Raised when the assistant emits an invalid tool call."""


@dataclass(frozen=True, slots=True)
class AssistantParameterSpec:
    name: str
    kind: str
    description: str
    required: bool = False
    default: object = _UNSET
    minimum: int | None = None
    maximum: int | None = None
    allowed_values: tuple[str, ...] = ()

    def describe(self) -> str:
        details = [self.kind]
        if self.allowed_values:
            details.append("one of " + ", ".join(self.allowed_values))
        if self.minimum is not None or self.maximum is not None:
            lower = self.minimum if self.minimum is not None else "-inf"
            upper = self.maximum if self.maximum is not None else "+inf"
            details.append(f"range={lower}..{upper}")
        if self.required:
            details.append("required")
        elif self.default is not _UNSET:
            details.append(f"default={self.default!r}")
        else:
            details.append("optional")
        return f"{self.name}: {self.description} ({', '.join(details)})"


@dataclass(frozen=True, slots=True)
class AssistantToolSpec:
    name: str
    description: str
    parameters: tuple[AssistantParameterSpec, ...] = ()

    def describe(self) -> str:
        if not self.parameters:
            return f"- {self.name}: {self.description} (no args)"
        params = "\n".join(f"  - {parameter.describe()}" for parameter in self.parameters)
        return f"- {self.name}: {self.description}\n{params}"


@dataclass(frozen=True, slots=True)
class AssistantToolCall:
    tool: str
    args: dict[str, object]


@dataclass(frozen=True, slots=True)
class AssistantHistoryTurn:
    user_text: str
    tool_name: str
    tool_args: dict[str, object]
    result_preview: str

    def describe(self) -> str:
        encoded_args = json.dumps(self.tool_args, sort_keys=True)
        return (
            f"user={self.user_text!r}\n"
            f"tool={self.tool_name} args={encoded_args}\n"
            f"result={self.result_preview}"
        )


@dataclass(frozen=True, slots=True)
class AssistantRequest:
    user_text: str
    state_snapshot: str
    tool_specs: tuple[AssistantToolSpec, ...]
    history: tuple[AssistantHistoryTurn, ...] = ()
    validation_error: str | None = None


DEFAULT_ASSISTANT_SYSTEM_PROMPT = (
    "You are the assistant shell for a toy neural operating system. "
    "Choose exactly one grounded tool call. "
    "Do not invent files, directories, programs, or kernel state. "
    "There is no real filesystem in this simulator. "
    "If the user asks about files or ls, use `list_resources` or `describe_capability`. "
    "If the user asks what is running or asks for running processes, use `show_processes`. "
    "If the user asks about disk details, prefer `show_disk`. "
    "Use only the listed tool names and only the listed argument names. "
    "If a tool takes no arguments, return `\"args\": {}` exactly. "
    "Return strict JSON only with the shape "
    '{"tool":"tool_name","args":{"arg_name":"value"}}'
    ". Do not wrap the JSON in markdown fences."
)


class AssistantProvider(Protocol):
    def complete(self, request: AssistantRequest) -> str:
        ...


@dataclass(slots=True)
class FakeAssistantProvider:
    """Deterministic provider used by tests."""

    responses: Mapping[str, str] = field(default_factory=dict)
    responder: Callable[[AssistantRequest], str] | None = None

    def complete(self, request: AssistantRequest) -> str:
        if self.responder is not None:
            return self.responder(request)
        if request.user_text in self.responses:
            return self.responses[request.user_text]
        raise AssistantValidationError(f"No fake assistant response registered for {request.user_text!r}")


class LocalTransformersAssistantProvider:
    """Local Hugging Face style provider for assistant routing."""

    def __init__(
        self,
        model_name_or_path: str,
        device: str = "cpu",
        max_new_tokens: int = 128,
        system_prompt: str = DEFAULT_ASSISTANT_SYSTEM_PROMPT,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.system_prompt = system_prompt
        self._model: Any | None = None
        self._tokenizer: Any | None = None

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._model is not None and self._tokenizer is not None:
            return self._model, self._tokenizer
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from transformers.utils import logging as transformers_logging
        except ImportError as exc:
            raise AssistantDependencyError(
                "Assistant shell requires optional dependency 'transformers'. "
                "Install with `python -m pip install -e \".[assistant]\"`."
            ) from exc

        previous_verbosity = transformers_logging.get_verbosity()
        transformers_logging.set_verbosity_error()
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
            if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
                tokenizer.pad_token_id = tokenizer.eos_token_id

            model = AutoModelForCausalLM.from_pretrained(
                self.model_name_or_path,
                torch_dtype="auto",
                low_cpu_mem_usage=True,
            )
        finally:
            transformers_logging.set_verbosity(previous_verbosity)
        model.to(self.device)
        model.eval()

        self._model = model
        self._tokenizer = tokenizer
        return model, tokenizer

    def complete(self, request: AssistantRequest) -> str:
        model, tokenizer = self._ensure_loaded()
        prompt = render_model_input(request, tokenizer=tokenizer, system_prompt=self.system_prompt)
        encoded = tokenizer(prompt, return_tensors="pt")
        model_device = next(model.parameters()).device
        encoded = {name: tensor.to(model_device) for name, tensor in encoded.items()}
        with torch.inference_mode():
            output_ids = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        input_length = encoded["input_ids"].shape[-1]
        generated = output_ids[0, input_length:]
        return tokenizer.decode(generated, skip_special_tokens=True).strip()


def create_assistant_provider(
    provider_name: str,
    model_name_or_path: str,
    device: str = "cpu",
    max_new_tokens: int = 128,
) -> AssistantProvider:
    if provider_name == "transformers":
        return LocalTransformersAssistantProvider(
            model_name_or_path=model_name_or_path,
            device=device,
            max_new_tokens=max_new_tokens,
        )
    raise ValueError(f"Unsupported assistant provider: {provider_name}")


def build_state_snapshot(state: BootState) -> str:
    device_lines = "\n".join(f"- {name}: {state.devices[name].value}" for name in sorted(state.devices))
    process_lines = "\n".join(
        (
            f"- {name}: status={state.processes[name].status.value} "
            f"pages={state.processes[name].memory_pages} "
            f"progress={state.processes[name].progress} wait={state.processes[name].wait_ticks}"
        )
        for name in sorted(state.processes)
    )
    interrupts = ", ".join(state.surfaced_interrupts) or "none"
    terminal_tail = "\n".join(f"- {line}" for line in state.terminal_buffer[-4:]) or "- <empty>"
    return (
        f"scenario={state.scenario_name} phase={state.phase.value} tick={state.tick} "
        f"boot_stage={state.boot_stage} shell_online={state.shell_online} terminal_mode={state.terminal_mode}\n"
        f"memory: used={state.used_memory_pages} total={state.total_memory_pages} "
        f"free={state.free_memory_pages} heap={state.heap_pages_mapped}/{state.target_heap_pages} "
        f"dirty={state.dirty_pages} fragmented={state.fragmented_pages} "
        f"pressure={state.memory_pressure_pages} shell_gap={state.pages_needed_for_shell}\n"
        f"network_required={state.shell_requires_net} interrupts={interrupts}\n"
        f"devices:\n{device_lines}\n"
        f"processes:\n{process_lines}\n"
        f"last_action={state.last_action}\n"
        f"last_effect={state.last_effect}\n"
        "filesystem: not implemented in this prototype; there are no real directories or files\n"
        f"terminal_tail:\n{terminal_tail}"
    )


def build_assistant_prompt(request: AssistantRequest) -> str:
    history_text = "\n\n".join(turn.describe() for turn in request.history) or "none"
    tool_text = "\n".join(spec.describe() for spec in request.tool_specs)
    example_text = (
        'Examples:\n'
        '- user: "show me memory pressure right now"\n'
        '  json: {"tool":"show_memory","args":{}}\n'
        '- user: "what devices are online?"\n'
        '  json: {"tool":"show_devices","args":{}}\n'
        '- user: "list everything running"\n'
        '  json: {"tool":"show_processes","args":{}}\n'
        '- user: "ls"\n'
        '  json: {"tool":"list_resources","args":{}}\n'
        '- user: "take 4 boot steps"\n'
        '  json: {"tool":"auto_boot","args":{"steps":4,"intent":"boot","until_shell_online":false}}\n'
    )
    validation_text = (
        f"Previous response was invalid: {request.validation_error}\n"
        "Correct it and output only a valid JSON tool call.\n\n"
        if request.validation_error is not None
        else ""
    )
    return validation_text + (
        f"Machine snapshot:\n{request.state_snapshot}\n\n"
        f"Available tools:\n{tool_text}\n\n"
        f"{example_text}\n"
        f"Recent tool history:\n{history_text}\n\n"
        f"User request:\n{request.user_text}\n\n"
        "JSON:"
    )


def build_assistant_messages(
    request: AssistantRequest,
    system_prompt: str = DEFAULT_ASSISTANT_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": build_assistant_prompt(request)},
    ]


def render_model_input(
    request: AssistantRequest,
    tokenizer: Any,
    system_prompt: str = DEFAULT_ASSISTANT_SYSTEM_PROMPT,
) -> str:
    messages = build_assistant_messages(request, system_prompt=system_prompt)
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_chat_template):
        try:
            return apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return f"{system_prompt}\n\n{build_assistant_prompt(request)}"


def parse_assistant_tool_call(
    raw_response: str,
    tool_specs: Sequence[AssistantToolSpec],
) -> AssistantToolCall:
    json_text = _extract_json_object(raw_response)
    try:
        payload = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise AssistantValidationError(f"Assistant did not return valid JSON: {exc}") from exc
    return validate_tool_call(payload, tool_specs)


def validate_tool_call(payload: object, tool_specs: Sequence[AssistantToolSpec]) -> AssistantToolCall:
    if not isinstance(payload, dict):
        raise AssistantValidationError("Assistant response must be a JSON object")
    tool_name = payload.get("tool")
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise AssistantValidationError("Assistant response must include a non-empty string field `tool`")
    raw_args = payload.get("args", {})
    if not isinstance(raw_args, dict):
        raise AssistantValidationError("Assistant response field `args` must be a JSON object")

    tool_lookup = {spec.name: spec for spec in tool_specs}
    if tool_name not in tool_lookup:
        resolved = _fuzzy_match_tool(tool_name, tool_lookup)
        if resolved is None:
            raise AssistantValidationError(f"Assistant chose unknown tool `{tool_name}`")
        tool_name = resolved
    spec = tool_lookup[tool_name]
    allowed_names = {parameter.name for parameter in spec.parameters}
    unexpected = sorted(name for name in raw_args if name not in allowed_names)
    if unexpected:
        if not spec.parameters:
            raw_args = {}
        else:
            raw_args = _remap_unexpected_args(raw_args, unexpected, spec)

    normalized_args: dict[str, object] = {}
    for parameter in spec.parameters:
        if parameter.name in raw_args:
            normalized_args[parameter.name] = _normalize_value(parameter, raw_args[parameter.name])
            continue
        if parameter.required:
            raise AssistantValidationError(f"Assistant omitted required arg `{parameter.name}` for `{tool_name}`")
        if parameter.default is not _UNSET:
            normalized_args[parameter.name] = parameter.default

    return AssistantToolCall(tool=tool_name, args=normalized_args)


def _fuzzy_match_tool(name: str, tool_lookup: dict[str, AssistantToolSpec]) -> str | None:
    normalized = name.strip().lower().replace("-", "_")
    for canonical in tool_lookup:
        if canonical.lower().replace("-", "_") == normalized:
            return canonical
    for canonical in tool_lookup:
        if normalized in canonical or canonical in normalized:
            return canonical
    words = set(normalized.split("_"))
    best_score = 0
    best_match: str | None = None
    for canonical in tool_lookup:
        canonical_words = set(canonical.lower().split("_"))
        overlap = len(words & canonical_words)
        if overlap > best_score:
            best_score = overlap
            best_match = canonical
    return best_match if best_score >= 1 else None


def _remap_unexpected_args(
    raw_args: dict[str, object],
    unexpected: list[str],
    spec: AssistantToolSpec,
) -> dict[str, object]:
    allowed_names = {parameter.name for parameter in spec.parameters}
    missing_required = [
        parameter.name for parameter in spec.parameters
        if parameter.required and parameter.name not in raw_args
    ]
    if len(unexpected) == 1 and len(missing_required) == 1:
        remapped = dict(raw_args)
        remapped[missing_required[0]] = remapped.pop(unexpected[0])
        return remapped
    cleaned = {name: value for name, value in raw_args.items() if name in allowed_names}
    return cleaned


@dataclass(slots=True)
class AssistantSidecar:
    provider: AssistantProvider
    max_history_turns: int = 4
    max_retries: int = 1
    history: list[AssistantHistoryTurn] = field(default_factory=list)

    def decide(self, user_text: str, state: BootState, tool_specs: Sequence[AssistantToolSpec]) -> AssistantToolCall:
        state_snapshot = build_state_snapshot(state)
        history = tuple(self.history[-self.max_history_turns :])
        last_error: AssistantValidationError | None = None
        for attempt in range(self.max_retries + 1):
            request = AssistantRequest(
                user_text=user_text.strip(),
                state_snapshot=state_snapshot,
                tool_specs=tuple(tool_specs),
                history=history,
                validation_error=str(last_error) if last_error is not None else None,
            )
            raw_response = self.provider.complete(request)
            try:
                return parse_assistant_tool_call(raw_response, request.tool_specs)
            except AssistantValidationError as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise
        raise last_error if last_error is not None else AssistantValidationError("Assistant did not produce a tool call")

    def record_result(self, user_text: str, tool_call: AssistantToolCall, result_text: str) -> None:
        preview = _preview_text(result_text)
        self.history.append(
            AssistantHistoryTurn(
                user_text=user_text.strip(),
                tool_name=tool_call.tool,
                tool_args=dict(tool_call.args),
                result_preview=preview,
            )
        )
        if len(self.history) > self.max_history_turns:
            self.history = self.history[-self.max_history_turns :]

    def reset(self) -> None:
        self.history.clear()


def _extract_json_object(raw_response: str) -> str:
    stripped = raw_response.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise AssistantValidationError("Assistant response did not contain a JSON object")
    return stripped[start : end + 1]


def _normalize_value(parameter: AssistantParameterSpec, value: object) -> object:
    if parameter.kind == "string":
        if not isinstance(value, str):
            raise AssistantValidationError(f"Arg `{parameter.name}` must be a string")
        normalized: object = value.strip()
    elif parameter.kind == "integer":
        normalized = _normalize_integer(parameter.name, value)
    elif parameter.kind == "boolean":
        normalized = _normalize_boolean(parameter.name, value)
    else:
        raise AssistantValidationError(f"Unsupported arg type `{parameter.kind}` for `{parameter.name}`")

    if parameter.allowed_values and normalized not in parameter.allowed_values:
        choices = ", ".join(parameter.allowed_values)
        raise AssistantValidationError(f"Arg `{parameter.name}` must be one of: {choices}")
    if isinstance(normalized, int):
        if parameter.minimum is not None and normalized < parameter.minimum:
            raise AssistantValidationError(f"Arg `{parameter.name}` must be >= {parameter.minimum}")
        if parameter.maximum is not None and normalized > parameter.maximum:
            raise AssistantValidationError(f"Arg `{parameter.name}` must be <= {parameter.maximum}")
    return normalized


def _normalize_integer(name: str, value: object) -> int:
    if isinstance(value, bool):
        raise AssistantValidationError(f"Arg `{name}` must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip(), 10)
        except ValueError as exc:
            raise AssistantValidationError(f"Arg `{name}` must be an integer") from exc
    raise AssistantValidationError(f"Arg `{name}` must be an integer")


def _normalize_boolean(name: str, value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    raise AssistantValidationError(f"Arg `{name}` must be a boolean")


def _preview_text(text: str, limit: int = 160) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3] + "..."
