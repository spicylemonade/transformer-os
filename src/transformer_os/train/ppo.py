from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from statistics import mean
from typing import Any

import torch
from torch import nn
from torch.distributions import Categorical
from torch.optim import AdamW
import yaml

from transformer_os.eval.baselines import PolicyFn, evaluate_policy, scripted_policy
from transformer_os.model.decoder import DecoderModel, gather_final_token
from transformer_os.runtime.io import ByteActionTokenizer, fit_tokens_to_context, pad_token_batches
from transformer_os.sim.actions import ACTION_NAMES
from transformer_os.sim.env import BootEnvironment
from transformer_os.sim.observe import build_prompt
from transformer_os.sim.state import BootState, ScenarioConfig
from transformer_os.train.curriculum import CurriculumScheduler


@dataclass(slots=True)
class PPOConfig:
    learning_rate: float = 5e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.1
    entropy_coef: float = 0.001
    value_coef: float = 0.5
    update_epochs: int = 2
    episodes_per_batch: int = 6
    minibatch_size: int = 16
    total_iterations: int = 8
    max_steps_per_episode: int = 48
    eval_interval: int = 2
    seed: int = 7
    device: str = "cpu"

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PPOConfig":
        return cls(**payload)


@dataclass(slots=True)
class RolloutStep:
    prompt_tokens: list[int]
    action_index: int
    old_logprob: float
    reward: float
    value: float
    done: bool
    scenario: str


@dataclass(slots=True)
class RolloutBatch:
    prompt_tokens: list[list[int]]
    actions: torch.Tensor
    old_logprobs: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    scenarios: list[str]


def load_ppo_config(path: str) -> PPOConfig:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"PPO config {path} must deserialize to a mapping")
    return PPOConfig.from_dict(payload)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _policy_logits_and_values(
    model: DecoderModel,
    tokenizer: ByteActionTokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    output = model(input_ids, attention_mask=attention_mask)
    last_logits = gather_final_token(output.logits, attention_mask)
    last_values = gather_final_token(output.values.unsqueeze(-1), attention_mask).squeeze(-1)
    start = tokenizer.config.action_token_offset
    stop = start + tokenizer.config.num_action_tokens
    return last_logits[:, start:stop], last_values


def policy_action(
    model: DecoderModel,
    tokenizer: ByteActionTokenizer,
    state: BootState,
    user_intent: str,
    device: torch.device,
    greedy: bool = False,
) -> tuple[str, int, float, float]:
    prompt = build_prompt(state, user_intent=user_intent)
    tokens = fit_tokens_to_context(
        tokenizer.encode_text(prompt, add_bos=True),
        tokenizer.config,
    )
    input_ids, attention_mask = pad_token_batches([tokens], tokenizer.config.pad_token_id)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    with torch.inference_mode():
        logits, values = _policy_logits_and_values(model, tokenizer, input_ids, attention_mask)
    distribution = Categorical(logits=logits)
    local_action = torch.argmax(logits, dim=-1) if greedy else distribution.sample()
    action_index = int(local_action.item())
    action_name = tokenizer.action_names[action_index]
    logprob = float(distribution.log_prob(local_action).item())
    value = float(values.item())
    return action_name, action_index, logprob, value


def model_policy(
    model: DecoderModel,
    tokenizer: ByteActionTokenizer,
    device: str = "cpu",
    greedy: bool = True,
) -> PolicyFn:
    torch_device = torch.device(device)

    def _policy(env: BootEnvironment, state: BootState, user_intent: str = "boot") -> str:
        del env
        action_name, _, _, _ = policy_action(
            model,
            tokenizer,
            state,
            user_intent=user_intent,
            device=torch_device,
            greedy=greedy,
        )
        return action_name

    return _policy


def _compute_advantages(
    rewards: list[float],
    values: list[float],
    dones: list[bool],
    gamma: float,
    gae_lambda: float,
) -> tuple[list[float], list[float]]:
    advantages = [0.0 for _ in rewards]
    gae = 0.0
    next_value = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        non_terminal = 0.0 if dones[index] else 1.0
        delta = rewards[index] + gamma * next_value * non_terminal - values[index]
        gae = delta + gamma * gae_lambda * non_terminal * gae
        advantages[index] = gae
        next_value = values[index]
    returns = [advantage + value for advantage, value in zip(advantages, values)]
    return advantages, returns


def resolve_max_steps_per_episode(config: PPOConfig, scenarios: list[ScenarioConfig]) -> int:
    if not scenarios:
        return config.max_steps_per_episode
    return max(config.max_steps_per_episode, max(scenario.max_ticks for scenario in scenarios))


def collect_rollouts(
    model: DecoderModel,
    tokenizer: ByteActionTokenizer,
    scenarios: list[ScenarioConfig],
    config: PPOConfig,
    device: torch.device,
    user_intent: str = "boot",
    max_steps_per_episode: int | None = None,
) -> RolloutBatch:
    steps: list[RolloutStep] = []
    if not scenarios:
        raise ValueError("collect_rollouts requires at least one scenario")
    episode_scenarios = list(scenarios)
    if len(episode_scenarios) < config.episodes_per_batch:
        episode_scenarios = [
            scenarios[index % len(scenarios)]
            for index in range(config.episodes_per_batch)
        ]
    max_steps = max_steps_per_episode or resolve_max_steps_per_episode(config, episode_scenarios)

    for scenario in episode_scenarios[: config.episodes_per_batch]:
        env = BootEnvironment(scenario)
        state = env.reset()
        episode_steps: list[RolloutStep] = []

        for _ in range(max_steps):
            action_name, action_index, logprob, value = policy_action(
                model,
                tokenizer,
                state,
                user_intent=user_intent,
                device=device,
                greedy=False,
            )
            prompt_tokens = fit_tokens_to_context(
                tokenizer.encode_text(build_prompt(state, user_intent=user_intent), add_bos=True),
                tokenizer.config,
            )
            result = env.step(action_name)
            done = result.terminated or result.truncated
            episode_steps.append(
                RolloutStep(
                    prompt_tokens=prompt_tokens,
                    action_index=action_index,
                    old_logprob=logprob,
                    reward=result.reward,
                    value=value,
                    done=done,
                    scenario=scenario.name,
                )
            )
            state = result.state
            if done:
                break

        advantages, returns = _compute_advantages(
            rewards=[step.reward for step in episode_steps],
            values=[step.value for step in episode_steps],
            dones=[step.done for step in episode_steps],
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
        )

        for step, advantage, ret in zip(episode_steps, advantages, returns):
            steps.append(
                RolloutStep(
                    prompt_tokens=step.prompt_tokens,
                    action_index=step.action_index,
                    old_logprob=step.old_logprob,
                    reward=ret,
                    value=advantage,
                    done=step.done,
                    scenario=step.scenario,
                )
            )

    return RolloutBatch(
        prompt_tokens=[step.prompt_tokens for step in steps],
        actions=torch.tensor([step.action_index for step in steps], dtype=torch.long),
        old_logprobs=torch.tensor([step.old_logprob for step in steps], dtype=torch.float32),
        returns=torch.tensor([step.reward for step in steps], dtype=torch.float32),
        advantages=torch.tensor([step.value for step in steps], dtype=torch.float32),
        scenarios=[step.scenario for step in steps],
    )


def ppo_update(
    model: DecoderModel,
    tokenizer: ByteActionTokenizer,
    optimizer: AdamW,
    batch: RolloutBatch,
    config: PPOConfig,
    device: torch.device,
) -> dict[str, float]:
    prompt_tokens = batch.prompt_tokens
    advantages = batch.advantages.to(device)
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    returns = batch.returns.to(device)
    actions = batch.actions.to(device)
    old_logprobs = batch.old_logprobs.to(device)

    total_policy_loss = 0.0
    total_value_loss = 0.0
    total_entropy = 0.0
    minibatches = 0

    for _ in range(config.update_epochs):
        indices = torch.randperm(len(prompt_tokens))
        for start in range(0, len(prompt_tokens), config.minibatch_size):
            minibatches += 1
            batch_indices = indices[start : start + config.minibatch_size]
            token_batch = [prompt_tokens[index] for index in batch_indices.tolist()]
            input_ids, attention_mask = pad_token_batches(token_batch, tokenizer.config.pad_token_id)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            logits, values = _policy_logits_and_values(model, tokenizer, input_ids, attention_mask)
            distribution = Categorical(logits=logits)
            chosen_actions = actions[batch_indices]
            new_logprobs = distribution.log_prob(chosen_actions)
            entropy = distribution.entropy().mean()

            sampled_advantages = advantages[batch_indices]
            sampled_returns = returns[batch_indices]
            sampled_old_logprobs = old_logprobs[batch_indices]

            ratio = torch.exp(new_logprobs - sampled_old_logprobs)
            unclipped = ratio * sampled_advantages
            clipped = torch.clamp(
                ratio,
                1.0 - config.clip_range,
                1.0 + config.clip_range,
            ) * sampled_advantages
            policy_loss = -torch.min(unclipped, clipped).mean()
            value_loss = torch.nn.functional.mse_loss(values, sampled_returns)

            loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_policy_loss += float(policy_loss.item())
            total_value_loss += float(value_loss.item())
            total_entropy += float(entropy.item())

    return {
        "policy_loss": total_policy_loss / max(1, minibatches),
        "value_loss": total_value_loss / max(1, minibatches),
        "entropy": total_entropy / max(1, minibatches),
        "mean_return": float(batch.returns.mean().item()),
        "mean_advantage": float(batch.advantages.mean().item()),
    }


def train_ppo(
    model: DecoderModel,
    tokenizer: ByteActionTokenizer,
    scenarios: list[ScenarioConfig],
    config: PPOConfig,
    device: str = "cpu",
    curriculum: CurriculumScheduler | None = None,
    validation_scenarios: list[ScenarioConfig] | None = None,
    holdout_scenarios: list[ScenarioConfig] | None = None,
) -> list[dict[str, float | int]]:
    torch_device = torch.device(device)
    model.to(torch_device)
    model.train()
    optimizer = AdamW(model.parameters(), lr=config.learning_rate)
    history: list[dict[str, float | int]] = []
    set_seed(config.seed)
    validation_suite = validation_scenarios or scenarios
    holdout_suite = holdout_scenarios or []
    model.eval()
    _, initial_validation_summary = evaluate_policy(
        model_policy(model, tokenizer, device=device, greedy=True),
        validation_suite,
        episodes_per_scenario=1,
    )
    best_score = (
        float(initial_validation_summary["success_rate"]) * 100.0
        - float(initial_validation_summary["mean_steps"])
    )
    best_state_dict: dict[str, torch.Tensor] | None = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }
    model.train()

    for iteration in range(config.total_iterations):
        rollout_scenarios = (
            curriculum.rollout_scenarios_for_iteration(
                iteration,
                config.total_iterations,
                config.episodes_per_batch,
            )
            if curriculum is not None
            else scenarios
        )
        rollout_max_steps = resolve_max_steps_per_episode(config, rollout_scenarios)
        batch = collect_rollouts(
            model,
            tokenizer,
            rollout_scenarios,
            config,
            torch_device,
            max_steps_per_episode=rollout_max_steps,
        )
        stats = ppo_update(model, tokenizer, optimizer, batch, config, torch_device)
        stats["iteration"] = iteration + 1
        stats["rollout_max_steps"] = rollout_max_steps
        stats["curriculum_stage"] = rollout_scenarios[-1].name
        if (iteration + 1) % config.eval_interval == 0:
            model.eval()
            _, validation_summary = evaluate_policy(
                model_policy(model, tokenizer, device=device, greedy=True),
                validation_suite,
                episodes_per_scenario=1,
            )
            stats["eval_success_rate"] = float(validation_summary["success_rate"])
            stats["eval_mean_steps"] = float(validation_summary["mean_steps"])
            score = float(validation_summary["success_rate"]) * 100.0 - float(validation_summary["mean_steps"])
            if holdout_suite:
                _, holdout_summary = evaluate_policy(
                    model_policy(model, tokenizer, device=device, greedy=True),
                    holdout_suite,
                    episodes_per_scenario=1,
                )
                stats["holdout_success_rate"] = float(holdout_summary["success_rate"])
                stats["holdout_mean_steps"] = float(holdout_summary["mean_steps"])
            if score > best_score:
                best_score = score
                best_state_dict = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
            model.train()
        history.append(stats)
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    return history


def build_behavior_cloning_dataset(
    scenarios: list[ScenarioConfig],
    tokenizer: ByteActionTokenizer,
    episodes_per_scenario: int = 8,
    user_intent: str = "boot",
) -> list[tuple[list[int], int]]:
    dataset: list[tuple[list[int], int]] = []
    for scenario in scenarios:
        for _ in range(episodes_per_scenario):
            env = BootEnvironment(scenario)
            state = env.reset()
            while True:
                action_name = scripted_policy(env, state, user_intent)
                prompt = build_prompt(state, user_intent=user_intent)
                dataset.append(
                    (
                        fit_tokens_to_context(
                            tokenizer.encode_text(prompt, add_bos=True),
                            tokenizer.config,
                        ),
                        tokenizer.action_names.index(action_name),
                    )
                )
                result = env.step(action_name)
                state = result.state
                if result.terminated or result.truncated:
                    break
    return dataset


def train_behavior_cloning(
    model: DecoderModel,
    tokenizer: ByteActionTokenizer,
    dataset: list[tuple[list[int], int]],
    device: str = "cpu",
    epochs: int = 8,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
) -> list[dict[str, float | int]]:
    torch_device = torch.device(device)
    model.to(torch_device)
    model.train()
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    history: list[dict[str, float | int]] = []

    for epoch in range(epochs):
        random.shuffle(dataset)
        losses: list[float] = []
        for start in range(0, len(dataset), batch_size):
            minibatch = dataset[start : start + batch_size]
            token_batch = [tokens for tokens, _ in minibatch]
            labels = torch.tensor([label for _, label in minibatch], dtype=torch.long, device=torch_device)
            input_ids, attention_mask = pad_token_batches(token_batch, tokenizer.config.pad_token_id)
            input_ids = input_ids.to(torch_device)
            attention_mask = attention_mask.to(torch_device)

            logits, _ = _policy_logits_and_values(model, tokenizer, input_ids, attention_mask)
            loss = nn.functional.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        history.append({"epoch": epoch + 1, "loss": mean(losses)})
    return history


def training_history_to_json(history: list[dict[str, float | int]]) -> str:
    return json.dumps(history, indent=2)
