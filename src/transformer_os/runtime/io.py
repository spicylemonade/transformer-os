from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from transformer_os.model.config import ModelConfig
from transformer_os.sim.actions import validate_action_count
from transformer_os.sim.observe import summarize_state
from transformer_os.sim.state import BootState, StepResult


@dataclass(frozen=True, slots=True)
class ByteActionTokenizer:
    config: ModelConfig
    action_names: tuple[str, ...]

    def __post_init__(self) -> None:
        validate_action_count(self.config.num_action_tokens)
        if len(self.action_names) != self.config.num_action_tokens:
            raise ValueError("Tokenizer action count must match the model config")

    def encode_text(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        encoded = list(text.encode("utf-8"))
        tokens: list[int] = []
        if add_bos:
            tokens.append(self.config.bos_token_id)
        tokens.extend(encoded)
        if add_eos:
            tokens.append(self.config.eos_token_id)
        return tokens

    def decode_text(self, token_ids: Sequence[int], skip_special: bool = True) -> str:
        output = bytearray()
        for token_id in token_ids:
            if 0 <= token_id <= 255:
                output.append(token_id)
                continue
            if skip_special:
                continue
            if token_id in self.action_token_ids:
                output.extend(f"<act:{self.action_name_from_token(token_id)}>".encode("utf-8"))
            elif token_id == self.config.bos_token_id:
                output.extend(b"<bos>")
            elif token_id == self.config.eos_token_id:
                output.extend(b"<eos>")
            elif token_id == self.config.pad_token_id:
                output.extend(b"<pad>")
        return output.decode("utf-8", errors="replace")

    @property
    def action_token_ids(self) -> tuple[int, ...]:
        return tuple(self.config.action_token_offset + index for index, _ in enumerate(self.action_names))

    def action_token(self, action_name: str) -> int:
        try:
            index = self.action_names.index(action_name)
        except ValueError as exc:
            raise ValueError(f"Unknown action for tokenizer: {action_name}") from exc
        return self.config.action_token_offset + index

    def action_name_from_token(self, token_id: int) -> str:
        index = token_id - self.config.action_token_offset
        try:
            return self.action_names[index]
        except IndexError as exc:
            raise ValueError(f"Unknown action token: {token_id}") from exc


def pad_token_batches(token_batches: Sequence[Sequence[int]], pad_token_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    if not token_batches:
        raise ValueError("token_batches must not be empty")
    max_len = max(len(batch) for batch in token_batches)
    input_ids = torch.full((len(token_batches), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(token_batches), max_len), dtype=torch.bool)
    for row, tokens in enumerate(token_batches):
        token_tensor = torch.tensor(tokens, dtype=torch.long)
        input_ids[row, : len(tokens)] = token_tensor
        attention_mask[row, : len(tokens)] = True
    return input_ids, attention_mask


def fit_tokens_to_context(tokens: Sequence[int], config: ModelConfig) -> list[int]:
    if len(tokens) <= config.max_seq_len:
        return list(tokens)
    trimmed = list(tokens[-(config.max_seq_len - 1) :])
    if trimmed and trimmed[0] == config.bos_token_id:
        return trimmed
    return [config.bos_token_id, *trimmed]


def render_banner(manifest: dict[str, object], state: BootState) -> str:
    return (
        "Transformer OS runtime\n"
        f"arch={manifest['architecture']} tokenizer={manifest['tokenizer']} "
        f"params={manifest['parameter_count']}\n"
        f"{summarize_state(state)}"
    )


def render_step_result(step_result: StepResult) -> str:
    suffix = "success" if step_result.state.completed else step_result.state.failure_reason or "running"
    summary = (
        step_result.info.get("summary")
        or step_result.state.last_effect
        or step_result.info.get("reason")
        or "Step completed."
    )
    return (
        f"{summary}\n"
        f"reward={step_result.reward:.3f} state={suffix}\n"
        f"{summarize_state(step_result.state)}"
    )
