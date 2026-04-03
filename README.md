# Transformer OS

`transformer-os` is a neural operating system prototype where the primary OS artifact is a transformer checkpoint plus a tiny fixed PyTorch host. The host handles only loading tensors, running inference, keeping a small runtime loop alive, and adapting stdin/stdout. The checkpoint is the installable policy ROM.

The project has two halves:

- a boot/runtime path that can load `artifacts/os.safetensors` and step through a toy OS session
- an OS-like simulator with scripted baselines and PPO training so the checkpoint can improve over time

## What This Is

- A greenfield research prototype for "weights as OS"
- A deterministic simulator with boot phases, devices, a process table, and coarse memory state
- A fixed decoder-only transformer shared by training and inference
- A checkpoint/manifest format that keeps train and runtime artifacts aligned

## What This Is Not

- A real kernel for x86 or ARM hardware
- A secure or performant operating system
- A replacement for Linux, BSD, or a hypervisor

## Quickstart

1. Install dependencies:

```bash
python -m pip install -e ".[dev]"
```

For the web terminal and/or assistant sidecar:

```bash
python -m pip install -e ".[ui,assistant,dev]"
```

For ISO packaging support too:

```bash
python -m pip install -e ".[ui,assistant,iso,dev]"
```

For the VM appliance builder and runner:

```bash
python -m pip install -e ".[ui,assistant,iso,vm,dev]"
```

2. Export a demo checkpoint:

```bash
python -m transformer_os export artifacts/os.safetensors --manifest artifacts/manifest.json --preset heuristic
```

3. Boot the runtime:

```bash
python -m transformer_os boot artifacts/os.safetensors --manifest artifacts/manifest.json --auto 8
```

Single-file bundle workflow:

```bash
python -m transformer_os bundle artifacts/os.safetensors artifacts/os.tos --manifest artifacts/manifest.json
python -m transformer_os boot artifacts/os.tos --auto 8
```

ISO wrapper workflow:

```bash
python -m transformer_os iso artifacts/os.tos artifacts/os.iso
python -m transformer_os boot artifacts/os.iso --auto 8
```

Launch directly from the ISO with auto-extraction:

```bash
python -m transformer_os launch artifacts/os.iso
python -m transformer_os launch artifacts/os.iso --mode ui
```

VM appliance workflow:

```bash
python -m transformer_os vmiso artifacts/os.tos artifacts/os-vm.iso --assistant-profile qwen-0.5b
python -m transformer_os vmrun artifacts/os-vm.iso
```

The VM appliance ISO is different from the lightweight carrier ISO:

- `os.iso` is a distribution wrapper that the host runtime can open directly
- `os-vm.iso` is a QEMU/OVMF appliance package that bundles a small EFI boot image plus a compressed guest rootfs, then auto-launches Transformer OS inside the guest

3a. Boot with an assistant shell sidecar:

```bash
python -m transformer_os boot artifacts/os.safetensors --manifest artifacts/manifest.json --assistant-model <local-or-hf-model>
```

3b. Boot with the recommended local assistant profile:

```bash
python -m transformer_os boot artifacts/os.safetensors --manifest artifacts/manifest.json --assistant-profile qwen-0.5b --assistant-device cuda
```

3c. Launch the ISO with the same Qwen sidecar in the terminal runtime:

```bash
python -m transformer_os launch artifacts/os.iso --assistant-profile qwen-0.5b --assistant-device cuda
```

3d. Build and boot a VM appliance ISO that bundles the same Qwen sidecar offline:

```bash
python -m transformer_os vmiso artifacts/os.tos artifacts/os-vm.iso --assistant-profile qwen-0.5b
python -m transformer_os vmrun artifacts/os-vm.iso
```

`vmrun` extracts the ISO's embedded EFI boot image and boots it alongside the ISO payload in QEMU so the guest can mount the bundled rootfs and start on the serial console.

4. Evaluate a baseline:

```bash
python -m transformer_os eval --baseline scripted --include-holdout
```

5. Train with PPO:

```bash
python -m transformer_os train artifacts/ppo-os.safetensors --manifest artifacts/ppo-manifest.json --init-checkpoint artifacts/os.safetensors --init-manifest artifacts/manifest.json
```

## Runtime Model

The default runtime uses a byte-plus-action tokenizer:

- byte tokens `0-255` encode text observations and user intent
- reserved tokens encode boot actions like `probe_disk`, `advance_boot`, and `schedule_shell`
- the host masks generation to the action-token range when it asks the model for the next kernel decision

This lets the same model architecture drive:

- simulator policy learning
- checkpoint export
- interactive runtime control

## Assistant Shell

The runtime can also host an optional assistant sidecar during the interactive session.

- It interprets free-form requests like "show me memory pressure", "what devices are online?", "list everything running", or "boot until the shell is ready"
- It does not replace the kernel checkpoint; it maps text onto a validated shell tool catalog grounded in live `BootState`
- There is still no real filesystem, so `ls` lists simulator resources rather than real directories
- Kernel decisions still flow through the checkpoint, even when the assistant routes a request like "boot until the shell is ready"
- The recommended starter profile is `qwen-0.5b`, which maps to `Qwen/Qwen2.5-0.5B-Instruct`
- `smollm2-360m` remains available as the faster but weaker fallback profile
- The sidecar is attached in the runtime itself, so Qwen works in terminal boot sessions, ISO launches, VM appliance guests, and the web UI

See `docs/assistant-shell.md` for the trust boundary and tool-calling model.

## Web Terminal

A minimal dark split-pane web terminal lets you boot and interact with the system in a browser:

```bash
python -m transformer_os ui artifacts/os.safetensors --manifest artifacts/manifest.json
```

With the assistant sidecar:

```bash
python -m transformer_os ui artifacts/os.safetensors --manifest artifacts/manifest.json --assistant-profile qwen-0.5b --assistant-device cuda
```

Then open `http://127.0.0.1:8080` in your browser.

## Repository Layout

- `src/transformer_os/model`: shared transformer config and decoder
- `src/transformer_os/runtime`: checkpoint loading, tokenizer, runtime host, and assistant sidecar
- `src/transformer_os/vm`: VM appliance builder and QEMU launcher
- `src/transformer_os/web`: minimal split-pane web terminal
- `src/transformer_os/sim`: deterministic environment, state types, and observation builder
- `src/transformer_os/train`: curriculum and PPO implementation
- `src/transformer_os/eval`: baselines and metrics
- `configs`: frozen model, training, and scenario configs
- `tests`: runtime contract, golden logits, simulator determinism, and baseline smoke tests

## Research Angle

The interesting question is not whether this beats a real kernel. The question is whether a single transformer policy can learn coordinated boot, scheduling, and coarse memory-management behavior inside a constrained simulated machine, then be shipped as the main system artifact.
