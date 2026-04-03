# Assistant Shell

The assistant shell is an optional sidecar layered on top of the existing runtime.

## Trust Boundary

- The checkpoint in `os.safetensors` still owns kernel decisions such as boot progression, device bring-up, memory actions, and scheduling.
- The assistant sidecar does not mutate simulator state directly.
- Instead, it maps user text onto a validated shell tool call, and the host executes that tool against live simulator state.

That means the system now has two roles:

- kernel checkpoint: chooses machine actions
- assistant sidecar: chooses grounded shell tools

This keeps the original artifact contract intact. The checkpoint remains the installable policy ROM, while the assistant is an optional userspace-like interpreter.

## Flow

```mermaid
flowchart LR
    userText[UserText] --> assistant[AssistantSidecar]
    bootState[BootStateSnapshot] --> assistant
    assistant --> toolCall[ValidatedToolCall]
    toolCall --> shellTools[ShellToolRegistry]
    shellTools --> readOnlyViews[ReadOnlyViews]
    shellTools --> runtimeOps[RuntimeOps]
    runtimeOps --> kernel[KernelCheckpoint]
    kernel --> simulator[BootEnvironment]
```

## Enabling It

Install the optional dependency:

```bash
python -m pip install -e ".[assistant]"
```

Then boot with a local or downloadable instruct model:

```bash
python -m transformer_os boot artifacts/os.safetensors --manifest artifacts/manifest.json --assistant-model <local-or-hf-model>
```

Useful flags:

- `--assistant-profile qwen-0.5b`
- `--assistant-provider transformers`
- `--assistant-device cpu`
- `--assistant-max-new-tokens 96`
- `--no-assistant`

## Recommended Starter Profile

The recommended first real sidecar is:

- profile: `qwen-0.5b`
- model: `Qwen/Qwen2.5-0.5B-Instruct`
- provider: `transformers`
- default max tokens: `96`

Example:

```bash
python -m transformer_os boot artifacts/os.safetensors --manifest artifacts/manifest.json --assistant-profile qwen-0.5b --assistant-device cuda
```

This profile is small enough to be practical for local experimentation while still being strong enough to follow the JSON tool-call contract on common shell-style prompts.

A faster fallback profile is also available:

- profile: `smollm2-360m`
- model: `HuggingFaceTB/SmolLM2-360M-Instruct`
- trade-off: faster startup and lower VRAM use, but weaker routing quality on `ls`-style prompts

## Grounded Tool Set

The assistant chooses from a fixed validated catalog, including:

- `show_memory`
- `show_devices`
- `show_processes`
- `show_disk`
- `show_bootlog`
- `list_resources`
- `summarize_state`
- `describe_capability`
- `step_kernel`
- `auto_boot`
- `explain_last_step`
- `clear_screen`

The model must emit strict JSON with one tool call, and the host validates both the tool name and the argument schema before execution.

## Session Behavior

When enabled, the assistant can help before and after `shell_online`.

- Before `shell_online`, it can inspect machine state or request safe runtime helpers such as `step_kernel` and `auto_boot`
- After `shell_online`, the same assistant continues to route shell-style inspection requests and exact built-ins still work

The kernel path itself does not change: runtime-changing assistant tools still delegate back into the checkpoint-driven `step_with_intent()` or `run_auto()` flow.

## What `ls` Means Here

There is still no real filesystem in this prototype.

If the user types `ls` or asks to "list files", the assistant should route to `list_resources` or `describe_capability(topic="filesystem")`. That keeps answers honest: the shell can list simulator resources, but not directories that do not exist.

## Current Limitations

- The assistant shell is optional and separate from the kernel checkpoint.
- It is only as good as the model you provide for tool routing.
- The simulator still has no real files, directories, pipes, or Unix processes.
- Runtime-changing operations are intentionally narrow and validated.
