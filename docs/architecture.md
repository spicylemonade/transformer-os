# Architecture

## Core Idea

The prototype splits responsibilities into a tiny fixed host and a weight-defined policy:

- Host: tensor runtime, checkpoint loading, KV-cache lifecycle, stdin/stdout, and the outer decode loop
- Checkpoint: the policy that chooses boot, scheduling, and memory actions
- Simulator: a deterministic OS-like world used for evaluation and training

## Main Components

### Shared Model

- `src/transformer_os/model/config.py`
- `src/transformer_os/model/decoder.py`

The decoder-only transformer is the single architecture used by:

- checkpoint export
- PPO training
- runtime inference

The model predicts the next action token from a textual snapshot of machine state.

### Runtime Host

- `src/transformer_os/runtime/checkpoint.py`
- `src/transformer_os/runtime/io.py`
- `src/transformer_os/runtime/host.py`

The runtime host:

- loads `os.safetensors`
- validates `manifest.json`
- builds a byte-plus-action tokenizer
- maintains a transcript and KV-cache
- asks the checkpoint for the next action
- applies that action to the toy machine

### Simulator

- `src/transformer_os/sim/state.py`
- `src/transformer_os/sim/env.py`
- `src/transformer_os/sim/observe.py`
- `src/transformer_os/sim/actions.py`

The simulator models:

- boot phases: `PRE_KERNEL`, `KERNEL_INIT`, `USERSPACE`
- devices: `console`, `disk`, `timer`, `net`
- processes: `init`, `logger`, `shell`
- memory state: mapped pages, dirty pages, fragmentation
- pending device interrupts and coarse wait-time accounting

### Training And Evaluation

- `src/transformer_os/train/curriculum.py`
- `src/transformer_os/train/ppo.py`
- `src/transformer_os/eval/baselines.py`
- `src/transformer_os/eval/metrics.py`

Training uses PPO over the same action vocabulary the runtime host consumes. Scripted, greedy, and random baselines are provided to keep the simulator honest before claiming learned behavior matters.

## Data Flow

```mermaid
flowchart LR
    sim[SimulatorState] --> obs[ObservationBuilder]
    obs --> tok[BytePlusActionTokenizer]
    tok --> model[DecoderModel]
    model --> act[ActionToken]
    act --> host[RuntimeHostOrTrainer]
    host --> sim
```

## Invariants

- The runtime host never contains command-specific boot logic beyond generic action dispatch.
- The model config is shared between train and infer codepaths.
- Checkpoints are exported in the same bundle format the runtime consumes.
- The simulator remains pure application logic with no neural-network code inside it.

## Scope Boundaries

Inside scope:

- toy boot flow
- device bring-up
- coarse memory-management actions
- process spawning and scheduling
- checkpoint export, runtime boot, PPO training, baseline evaluation

Outside scope:

- real hardware boot sectors
- actual MMU/page tables
- real syscalls
- real filesystems
- real userspace isolation
