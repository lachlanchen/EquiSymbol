# One pass over the aligned examples

[Prospective task and decision](protocol.md)

Use the original clean and damaged English addresses and their original Chinese targets. Keep all News Commentary, TED2020 and OPUS-100 teaching rows after the WMT25 exclusion. Keep the earlier calibration split outside the fit. Use one pass with the damaged view on every third original row. For English, rejoin the original ink addresses, compress them with the ASCII subset of the inherited byte-pair merges and check recovery of every mark. Each letter tied to a run has its own output address. Prune the English input inventory to ordinary possible runs, distinct unknowns and the task boundary. Use fixed control positions for a translation query. The only target actions are single glyphs or stop. Initialize a glyph from its original single-piece vector, or from the mean of its original spelling when that vector is absent. Tie its generator row and autoregressive input. No teacher, instructed completion or synthetic answer.

At a step let g denote the generator softmax. For each recognized source address j one key depends on its contextual run, its glyph and where it occurs inside that run. The next hidden state supplies a query. Normalize the dot products over addresses to a distribution c. For each mark y the output law is

```
p(y) = (1 − a) g(y) + a sum{c(j) | visible(j) = y}
```

Here a is a learned sigmoid of the state or zero if the source has no eligible address. Stop has no copy address. Minimize the negative log mixture probability with an additional 0.25 times generator cross-entropy to keep a generator-only path usable. The target is a visible mark. No observed label tells the system which source occurrence produced it. Evaluate the free mixture and generator ablation separately from the same fitted weights.

Use the original packing eligibility, joint length buckets, seed 30270228 and AdamW with gradient norm limit 1, 0.9/0.95 moment coefficients, 0.01 decay on matrices, a linear first 5% of updates then cosine to one tenth. Use a peak of 0.000025 for the inherited body, 0.00006 for the source and glyph embeddings and 0.0004 for the new alignment projections. Use bfloat16 matrix products with full precision updates. Check the causal attention implementation and route gradients before training. Size batches to fit the GPU by a training-only memory and timing check. No held scores for this choice. Hash the order before the first permanent update. Evaluate the final state. If the projected duration exceeds five hours before fitting, use the largest prefix of complete shuffled batches projected to fit in five hours. Report this as a resource limit. Stop on a nonfinite loss or gradient. Preserve error logs and never pick an intermediate state by test performance.
