# Roadmap

## Completed In This Scaffold

- Shared decoder-only transformer model
- Checkpoint + manifest bundle format
- Runtime host with checkpoint loading and interactive stepping
- Deterministic simulator with boot phases, devices, memory state, and processes
- Scripted, greedy, and random baselines
- PPO training loop
- Generalization scenario support and latency-aware evaluation

## Next Technical Steps

1. Improve the simulator reward surface and failure modes so PPO has richer credit assignment than simple boot completion.
2. Add more workload families such as competing shell sessions, disk-heavy logger bursts, and device flakiness.
3. Distill larger or better-trained policies into smaller checkpoints that boot faster in the runtime host.
4. Explore a second host implementation later to strengthen the claim that the checkpoint is the main OS artifact rather than the Python runtime.

## Demo Path

1. Export a heuristic checkpoint.
2. Boot it in the runtime host.
3. Evaluate it against scripted, greedy, and random baselines.
4. Replace it with a PPO-trained checkpoint and compare metrics on train and holdout scenarios.
