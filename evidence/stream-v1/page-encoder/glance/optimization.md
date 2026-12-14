# Can a reader learn to see less?

These specifications extend the [shared-reader design](design.md). They fix both training stages before the first GPU step. The four question models use the same inputs and supervision. Every model must form the answer as an address in the original pictures.

## Images

The [ordered batches](training-pages.json) contain 2,097,152 windows and 1,610,612,736 positions, including padding and document breaks. They cover all 13 training collections. The 95,181 windows from the library and the 40,160 from the early books enter in full. Joint supervision uses the [original 39.69M visual model](../ink-replay.json) on the same printing, mask and positions. Only it sees both its 128 extra camera features and the common 256 area averages. There is no camera cache in the new reader.

The student sees each cell as a 16 × 16 plane. The same two blocks run over groups of four on each of three passes. Offsets are 0, 2, 0, except in the fixed comparison where they are always zero. Each pass has its own learned bias for the four slots. The edges are zero-padded without wrap, and we clear invalid positions between passes. Each cell has a local skip with its two immediate neighbours. There are 32 channels per cell, or 64 for the wider reader.

An adapter projects a selected state to the 256 channels of the frozen painter. Apply its image and naming layers without changing either one. Quantize every predicted pixel to a byte before computing the name probabilities. The gradient passes directly through rounding. For each valid site use the sum of

- negative log probability of the three correct address digits, in nats
- 24 times mean squared pixel error against the clean training face, with intensities in [0,1]
- twice one minus cosine similarity, computed as 2 × (1 − cosine), between projected student and teacher states
- 0.7 times the sum of the three temperature-scaled teacher divergences.

For each divergence divide both sets of logits by two, use KL(teacher || student) on the resulting laws, then multiply by four. Average the 144 masked positions and add 0.12 times the average over the 24 visible probes. Exclude structural sites from both denominators. Average over two 64-window microbatches per update. Use the earlier [printing and masking rules](../../../../research/stream_visual_pretraining.py), with microbatch indices starting at zero. Only the final field moves to the question task. Initial field and adapter seeds are 821440 and 821441.

## Questions

A distribution on intervals can express a preference for a location even if the answer appears many times. For each request keep the negative log of the sum of probabilities of all correct intervals. Add half the temperature-scaled divergence from the frozen [visual span reader](../questions/fit-pages.json) on all legal intervals. The teacher sees only training cases during learning. Invalid starts and lengths have no mass. The student's two endpoint projections have rank 32. For the direct comparison omit the entire image pretraining stage. All models use seed 821442 for the question layers and 821443 for dropout.

## Optimization and validation

Use BF16 autocast with FP32 weights and AdamW with moments 0.9 and 0.95. Apply weight decay 0.1 to arrays of two or more dimensions and clip the global Euclidean gradient norm to one. Warm up linearly over the first rounded 5% of updates, then decay with a cosine to 10% of peak. For image pretraining the peak is 0.0012. For questions use 0.0003 on a pretrained field and 0.0008 on the new head or a fresh field. Report resource use, training steps, terminal weights and optimizer state. Keep only the latest recovery generation plus any putative successor until its digest is written.

Run a disposable probe on the first 48 image batches for each model, and the first 48 full-width batches of 32 training requests with 960-cell padding for the wider question network. Reinitialize from the same seeds after the probe. Require peak allocation under 19 GiB, finite losses and gradients, and a wall projection below 100 minutes per stage based on the final 32 probe updates. Recovery after interruption requires matching weights, schedule, source pins and random state. Training from a recovery point never changes the evaluation rule. An unqualified model stays experimental without supplanting the current reader.
