# Pretraining a compact English–Chinese visual language model

## Decision before training

Train one new backbone from random weights. Use the 16-block, width-640 [configuration measured on one and two cards](pilot/README.md). The [row sharing experiment](sharing/README.md) selects 4,096 full-width rows including the reserved symbols. Allocate half width to the others, using frequencies over the new **training** partitions. Follow the [two-seed shape decision](shape-plan.md). No weights from a pilot, external language model, generator or OCR system initialize the backbone.

### Corpus and coverage

Combine the private [reference shelf and lexical histories](library-plan.md), literary texts, MiniMind, English and Chinese Wikipedia, TinyStories, FineWeb-Edu, Cosmopedia, Chinese educational prose and [FineMath 4+](https://huggingface.co/datasets/HuggingFaceTB/finemath). The first [training manifest](corpus-sources.json) and [supplement](../../research/stream_extra.py) pin different files. MiniMind, TinyStories and some educational sources include curated or synthetic material. This project did not create those original corpora. Respect the [exclusions](data-split.md) and withhold all test outputs until the corresponding predictor is fixed. When the library uses a different partition rule, remove training records with a complete held-record match. Count duplicate addresses across source collections.

Train on 90,112 batches of 128 sequences of 1,024 targets. Expose every retained training stream once within the first 73,728 updates. Independently shuffle consecutive 1,024-position windows and move the window boundaries between passes. The tails wrap at document-stream boundaries. Additional exposures emphasize education and the small book collections. Use a second mixture for the last 16,384 steps with a larger share of dictionary and book records. Record both mixtures, block order and all source and destination identities. A training target is an exposure. The planned 11,811,160,064 exposures will include many repeats.

### Optimisation and resources

Use AdamW with β₁ = 0.9, β₂ = 0.95, decay 0.1 on matrices only, unit global gradient clipping and a linear 1,024-update warmup. Decay the peak rate of 0.0008 to 0.000064 by cosine. Use BF16 matrix products, FP32 master parameters and optimizer state, and all 16,384 categories in the loss. Use 16 sequences per microbatch on each of two RTX 4090 D GPUs, or the same global batch with eight accumulations on one. Limit allocated device memory to 14.6 GiB per card, host memory to 22 GiB and swap to zero. Allow 17 hours for the fit. Record any restart, data order, actual learning curve, measured device memory and whole-board energy when available. Other processes on a card contribute to its energy counter.

### Checks and action

Record development loss by source at fixed intervals. Inspect gradient stability and stop on nonfinite states. Preserve the latest reproducible optimizer state and milestones. Use the final weights for post-training if their mean of source development losses is within 0.02 nats of the best checkpoint, else restore the best development checkpoint. Keep the base predictor separate from any derived chat model. Compare next-token loss, conventional multiple-choice benchmarks, held free generation, context exchange, translation, and real uncut documents separately. The purpose of training is to improve test behaviour on new sources. A higher processing rate, a smaller parameter count or a loss decrease alone cannot establish usable dialogue, historical accuracy or parity with larger systems.
