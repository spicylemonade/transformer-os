from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class ModelConfig:
    architecture: str = "decoder_v1"
    tokenizer_name: str = "byte_plus_actions_v1"
    vocab_size: int = 283
    max_seq_len: int = 256
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    mlp_hidden_mult: int = 4
    dropout: float = 0.0
    pad_token_id: int = 256
    bos_token_id: int = 257
    eos_token_id: int = 258
    action_token_offset: int = 259
    num_action_tokens: int = 24
    tie_weights: bool = True
    value_head: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        expected_vocab_size = self.action_token_offset + self.num_action_tokens
        if self.vocab_size != expected_vocab_size:
            raise ValueError(
                "vocab_size must equal action_token_offset + num_action_tokens "
                f"({expected_vocab_size})"
            )
        if self.max_seq_len < 32:
            raise ValueError("max_seq_len should be at least 32 tokens")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def action_token_ids(self) -> tuple[int, ...]:
        start = self.action_token_offset
        stop = self.action_token_offset + self.num_action_tokens
        return tuple(range(start, stop))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        return cls(**data)


def load_model_config(path: str | Path) -> ModelConfig:
    config_path = Path(path)
    suffix = config_path.suffix.lower()
    raw_text = config_path.read_text(encoding="utf-8")
    if suffix in {".yaml", ".yml"}:
        payload = yaml.safe_load(raw_text)
    elif suffix == ".json":
        payload = json.loads(raw_text)
    else:
        raise ValueError(f"Unsupported config format: {config_path}")
    if not isinstance(payload, dict):
        raise ValueError(f"Model config {config_path} must deserialize to a mapping")
    return ModelConfig.from_dict(payload)


def save_model_config(config: ModelConfig, path: str | Path) -> None:
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = config_path.suffix.lower()
    payload = config.to_dict()
    if suffix in {".yaml", ".yml"}:
        config_path.write_text(
            yaml.safe_dump(payload, sort_keys=False),
            encoding="utf-8",
        )
        return
    if suffix == ".json":
        config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return
    raise ValueError(f"Unsupported config format: {config_path}")
