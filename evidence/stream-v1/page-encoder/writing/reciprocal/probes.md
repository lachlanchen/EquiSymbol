# Testing a shared visual projection on one and two GPUs

The encoder maps ink to features. The decoder can share the transpose of this map or learn a separate matrix that starts at exactly the same value. The [comparison](design.md) holds the training order, action set and alphabet fixed. The separate matrix adds 24,576 entries. The shared and separate versions contain 537,019 and 561,595 trainable parameters. The frozen 460,117-parameter interpreter used to teach them is counted separately. Storage of pictures, token converters and page segmentation have their own costs.

The first batch had 11,191 supervised actions, including 8,026 drawing targets. On one RTX 4090 D the norm of the input contribution to the shared gradient was 236.12. The drawing contribution had norm 101.95. Their sum agreed with a direct backward pass to relative error 3.84 × 10⁻⁸. On two cards the corresponding discrepancy was 4.67 × 10⁻⁸. Direct gradients under single-card accumulation and two-card reduction agreed to 3.41 × 10⁻⁸. All three comparisons used the same two lanes. A gradient sum is meaningful only while the two separate copies are still equal.

| Check | Shared, ms per update for stages 1–5 | Separate, ms per update for stages 1–5 |
|---|---:|---:|
| [Single GPU](check-1.json) | 66.7, 72.2, 55.6, 75.7, 85.0 | 74.3, 64.0, 57.9, 71.5, 67.9 |
| [Dual GPU](check-2.json) | 40.6, 50.5, 51.6, 42.1, 44.2 | 48.6, 45.7, 44.5, 45.7, 43.4 |

Each check included 13 boundary batches and 12 warm-up batches, followed by 80 updates sampled per stage. All 425 updates per model on each configuration were discarded. The five-stage projection for the slower arm was 7,560 s. This qualified both for the entire [165,707-step schedule](tied/schedule.json), including 8,656,392,405 input positions and 2,004,016,578 supervised actions over repeated exposures. The estimate excludes checkpointing and validation. It does not measure final quality or end-to-end deployment time.
