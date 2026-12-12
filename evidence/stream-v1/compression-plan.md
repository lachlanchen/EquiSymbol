# How much capacity can a tied model share?

The 96-dimensional table missed the full shared table by 0.22–0.23 development nats in the smaller [benchmark](symbol/README.md). Try compressing only infrequent rows. Compare an independent change that uses the same middle layers twice. Neither change merges symbol identities. Every output uses a single normalized distribution. Each zero input to the final bias-free projection induces probability 1/16,384 per symbol.

Use the new reversible byte code and screened MiniMind documents. An eight-step decoder has width 384, six query heads, three key heads, a 1,024-unit gated hidden layer, rotary positions and a tied matrix. Compare four implementations.

* **Shared** keeps every row and all eight layers.
* **Tail** keeps the 4,080 most frequent ordinary codes and all controls at full width. It projects each other 192-dimensional key into the same residual space through one learned matrix. Ranks come exclusively from training counts.
* **Random** keeps 4,080 randomly selected ordinary codes and all controls. Its parameter count matches Tail.
* **Loop** uses the full table. Four middle layer applications use two sets of parameters twice, in the same order. The two layers on each end stay separate. Cache entries remain separate at every depth.

Each receives the same training blocks within each of two seeds, 8128 and 6773. Each run takes 4,096 AdamW updates of 8,192 targets with 256 positions per context, linear warmup for 256 steps to 0.0009 followed by cosine decay to 10% of peak. Measure complete development and test blocks at the final step, with no early selection. Use the first 4,096 symbols and the remaining 12,288 as separate strata according to the fixed frequency ordering, including controls in the first group. Characterize the frequency control by its loss difference in each seed.

A compressed design qualifies for scaling if its increase in held development loss is at most 0.03 nats per symbol in both seeds and it uses fewer total parameters. Among qualifying designs use the fewest parameters. Otherwise keep the full shared matrix and distinct layers. Test losses describe the decision after selection. The experiment is an architecture comparison at this budget. The result need not persist on another scale or data mixture. Use a single RTX 4090 D, no concurrent GPU job, 12 GiB device allocation, 8 GiB host memory, zero swap, two-hour limit.
