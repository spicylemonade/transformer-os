from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import torch
from torch import Tensor, nn

from transformer_os.model.config import ModelConfig


KVCache = tuple[tuple[Tensor, Tensor], ...]


@dataclass(slots=True)
class DecoderOutput:
    logits: Tensor
    values: Tensor | None
    past_key_values: KVCache | None
    hidden_states: Tensor | None = None


class SelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        batch_size, seq_len, channels = hidden_states.shape
        q = self.q_proj(hidden_states).view(batch_size, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(batch_size, seq_len, self.n_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(batch_size, seq_len, self.n_heads, self.head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        past_length = 0
        if past_key_value is not None:
            past_key, past_value = past_key_value
            past_length = past_key.shape[2]
            k = torch.cat((past_key, k), dim=2)
            v = torch.cat((past_value, v), dim=2)

        total_length = k.shape[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        query_positions = torch.arange(
            past_length,
            past_length + seq_len,
            device=hidden_states.device,
        ).unsqueeze(-1)
        key_positions = torch.arange(total_length, device=hidden_states.device).unsqueeze(0)
        causal_mask = key_positions <= query_positions
        scores = scores.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), torch.finfo(scores.dtype).min)

        if attention_mask is not None:
            if attention_mask.shape[1] != total_length:
                raise ValueError(
                    "attention_mask must match the full key length. "
                    f"Expected {total_length}, received {attention_mask.shape[1]}"
                )
            expanded_mask = attention_mask[:, None, None, :].to(dtype=torch.bool)
            scores = scores.masked_fill(~expanded_mask, torch.finfo(scores.dtype).min)

        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        attended = torch.matmul(attn_weights, v)
        attended = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, channels)
        output = self.out_proj(attended)
        present = (k, v) if use_cache else None
        return output, present


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden_dim = config.d_model * config.mlp_hidden_mult
        self.net = nn.Sequential(
            nn.Linear(config.d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.net(hidden_states)


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(config.d_model)
        self.ffn_norm = nn.LayerNorm(config.d_model)
        self.attn = SelfAttention(config)
        self.ffn = FeedForward(config)

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None = None,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        attn_output, present = self.attn(
            self.attn_norm(hidden_states),
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states = hidden_states + attn_output
        hidden_states = hidden_states + self.ffn(self.ffn_norm(hidden_states))
        return hidden_states, present


class DecoderModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.n_layers))
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight
        self.value_head = nn.Linear(config.d_model, 1) if config.value_head else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        past_key_values: KVCache | None = None,
        use_cache: bool = False,
        return_hidden_states: bool = False,
    ) -> DecoderOutput:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be rank 2, received {tuple(input_ids.shape)}")

        batch_size, seq_len = input_ids.shape
        past_length = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        total_length = past_length + seq_len
        if total_length > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {total_length} exceeds max_seq_len {self.config.max_seq_len}"
            )

        if attention_mask is None:
            attention_mask = torch.ones(
                batch_size,
                total_length,
                dtype=torch.bool,
                device=input_ids.device,
            )
        else:
            attention_mask = attention_mask.to(device=input_ids.device, dtype=torch.bool)

        positions = torch.arange(
            past_length,
            total_length,
            device=input_ids.device,
            dtype=torch.long,
        )
        hidden_states = self.token_embedding(input_ids) + self.position_embedding(positions)
        hidden_states = self.dropout(hidden_states)

        next_cache: list[tuple[Tensor, Tensor]] = []
        cache_iter: Iterable[tuple[Tensor, Tensor] | None]
        if past_key_values is None:
            cache_iter = (None for _ in self.blocks)
        else:
            cache_iter = past_key_values

        for block, layer_cache in zip(self.blocks, cache_iter):
            hidden_states, present = block(
                hidden_states,
                attention_mask=attention_mask,
                past_key_value=layer_cache,
                use_cache=use_cache,
            )
            if present is not None:
                next_cache.append(present)

        hidden_states = self.final_norm(hidden_states)
        logits = self.lm_head(hidden_states)
        values = None
        if self.value_head is not None:
            values = self.value_head(hidden_states).squeeze(-1)
        return DecoderOutput(
            logits=logits,
            values=values,
            past_key_values=tuple(next_cache) if use_cache else None,
            hidden_states=hidden_states if return_hidden_states else None,
        )


def final_token_indices(attention_mask: Tensor) -> Tensor:
    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must be rank 2")
    lengths = attention_mask.to(dtype=torch.long).sum(dim=1)
    return torch.clamp(lengths - 1, min=0)


def gather_final_token(sequence_tensor: Tensor, attention_mask: Tensor) -> Tensor:
    indices = final_token_indices(attention_mask)
    batch_positions = torch.arange(sequence_tensor.shape[0], device=sequence_tensor.device)
    return sequence_tensor[batch_positions, indices]
