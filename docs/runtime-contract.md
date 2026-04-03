# Runtime Contract

## Artifact Shape

The runtime can consume either:

- a two-file artifact pair:
  - `os.safetensors`: the checkpoint tensors
  - `manifest.json`: the manifest describing how to wire those tensors into the fixed decoder host
- or a single-file bundle such as `os.tos`, which packages both files into one archive
- or an ISO wrapper such as `os.iso`, which embeds `os.tos` plus a tiny launcher script as a distribution container
- or a VM appliance ISO such as `os-vm.iso`, which embeds a Linux guest environment, boots in QEMU/OVMF, and auto-launches the bundled `os.tos` artifact plus a local sidecar model inside the guest

The checkpoint remains the main installable payload. The host is intentionally fixed and small.

## Artifact Classes

- `os.safetensors` + `manifest.json`: the canonical train/runtime artifact pair
- `os.tos`: single-file bundle used as the portable neural OS payload
- `os.iso`: host-opened carrier ISO that still relies on the host runtime
- `os-vm.iso`: VM appliance package containing a small EFI boot image plus a compressed guest rootfs that boots a Linux guest and then enters the existing Transformer OS terminal runtime

## Manifest Fields

The manifest currently records:

- `format_version`
- `architecture`
- `tokenizer`
- `created_at`
- `config`
- `action_names`
- `parameter_count`
- `parameters`
- optional `metadata`

`config` is the exact `ModelConfig` payload required to reconstruct the decoder.

## Token Contract

The tokenizer is `byte_plus_actions_v1`.

- byte tokens `0-255` are raw UTF-8 bytes
- `256` is `<pad>`
- `257` is `<bos>`
- `258` is `<eos>`
- action tokens begin at `259`

The action tokens correspond one-to-one with the simulator action vocabulary in `src/transformer_os/sim/actions.py`.

## What Stays Outside The Weights

The following remain fixed host responsibilities:

- loading `safetensors`
- validating the manifest
- instantiating the decoder graph
- running the decode loop
- maintaining the KV-cache
- adapting stdin/stdout
- applying generic action dispatch to the simulator

This project treats that fixed layer as the ISA or microkernel. The checkpoint is the policy ROM installed on top of it.

## Train/Infer Consistency

Two tests protect the artifact story:

- `tests/test_manifest_roundtrip.py`
- `tests/test_runtime_golden_logits.py`

They ensure that:

- the manifest matches the saved tensors
- a checkpoint can be saved and loaded without changing logits on a fixed input

## Runtime Decode Rules

When the runtime asks the checkpoint for a kernel decision:

1. It serializes current machine state and user intent into a text prompt.
2. It tokenizes that prompt with the shared tokenizer.
3. It runs the fixed decoder.
4. It masks the output distribution to the action-token range.
5. It greedily selects the next action token.
6. It applies that action to the toy machine.

The host may print summaries, but the chosen system action must come from the checkpoint.
