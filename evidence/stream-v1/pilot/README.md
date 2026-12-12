# Fitting the model on a single card and a pair

The complete language network used 79,524,480 trainable parameters, including 6,758,400 in the shared frequency-ordered dictionary. A full-width shared dictionary would have used 10,485,760. The optical modules are additional. These pilot updates measure training cost, with all weights reset before training for quality.

| Cards | Operations | Sequences per card and microbatch | Targets/s | Highest allocated GB per card |
|---:|---|---:|---:|---:|
| 1 | PyTorch | 8 | 115,729 | 6.78 |
| 1 | Fused | 8 | 136,264 | 4.77 |
| 1 | Fused | 16 | 132,027 | 7.96 |
| 2 | PyTorch | 8 | 200,815 | 7.10 |
| 2 | Fused | 8 | 225,495 | 5.09 |
| 2 | Fused | 16 | 239,940 | 8.28 |

Both RTX 4090 D cards stayed on the same host. Each update processes 65,536 target positions, using 1,024 symbols per sequence. BF16 matrix operations, FP32 optimizer state, clipping and AdamW are shared. The [training kernels](../../../research/stream_kernels.py) fuse the categorical normalization with its derivative, the gated product with its derivative, and rotary coordinate operations. Training scores all 16,384 output classes. A separate [gradient check](../kernel-check.json) finds relative L2 errors below 0.006 on two small models. The full first-step loss differences between implementations and microbatch sizes were below 0.00003 nats. Averaging two devices gave a relative difference under 0.0023 from the corresponding one-card gradient for all three settings.

Run the [pilot](../../../research/pilot_stream.py) first on a single device, then on the pair. The [one-card](card1.json) and [two-card](card2.json) records include update timings, commands' input identities and complete first-gradient checksums. Each measured wall interval uses the slower rank, includes synchronization and excludes the first three steps, model restore, initial corpus indexing and data transit before the loop. PyTorch contributed six measured steps per configuration and the faster versions 17 and 33. Throughput estimates are brief and can change with clocks, communication, input and validation costs. The [plan](../kernel-plan.md) fixes the resource and numerical checks.
