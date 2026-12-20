# Where can a visual reader save two milliseconds?

[Measured speed and accuracy](../reading-schedule/) · [Complete session boundary](../../../research/page_inquiries/runtime.py) · [Original training comparison](../reading-schedule/ordered.json)

The six-layer reader uses 20,519,132 learned entries including assignments. It answered two questions about one previously unseen picture in 4.82 and 4.93 ms at the median on the two main print conditions. Relative to the original prefix-sharing Qwen measurements these times give factors of 60.57 and 86.60. To reach a factor of 100 in that statistic the medians would have to fall to about 2.92 and 4.27 ms. The [smaller reader](../page-first/) lost correct answers after separating the page from the question for three layers. Keep all six layers and the full normalization over visual signs. Look first for work that can be shared without changing the evidence.

## Training inputs only

Use the same 32 training passages in PNG and JPEG as the original admission. Check the digest of every file against the original measured record. The second question comes from the next passage cyclically, after the first response returns. These inputs have no role in estimating evaluation quality. They differ in layout and script mix from the bilingual comparison.

First time the **host transformations** from encoded bytes through the detector input. Preserve every normalized strip, its dimensions, the page geometry and its original pixels. Test one warm pass then seven alternating passes in fixed source order and its reverse. Record all times, per-stage medians, distributions of shapes and byte counts. Separately count how much of the critical path could be removed by eliminating each stage. These calls use no neural network. Budget one CPU, 3 GiB host RAM, zero swap and 10 minutes.

Next measure the **complete reader** in its own process on one RTX 4090 D with one CPU, at most 19 GiB device and 20 GiB host, zero swap and 30 minutes. Preserve the original boundary, including decoding, two questions, rendering, spelling and device synchronizations. After warmup alternate ordinary and instrumented runs over five passes, reversing direction every pass. Paired calls must preserve the original decisions, images, locations and scores. Attribute the instrumented time to camera preparation, detection, optical recognition, question representation, interaction, the full language pass, rendering and spelling. Report additional synchronization explicitly. Use ordinary times for comparison.

Use these budgets to choose a change that can plausibly save time in a complete user interaction. Freeze any change and its performance criteria before a further evaluation on the earlier requests. Cost of fresh images, changed spellings, operational limits, one-time storage, latency and energy belong in separate columns. The aggregate pass ratio alone cannot support a claim about a typical question.
