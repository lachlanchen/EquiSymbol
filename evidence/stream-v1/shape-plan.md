# Can viewing a symbol help fit a shared language weight?

In the [small language study](symbol/README.md), true ink gave a gain over shuffled ink with a conditional readout, but that readout trailed a conventional tied matrix. The [second study](sharing/README.md) identified a competitive frequency allocation. Here the question is whether shape similarity helps that choice at the full 79.5M scale.

Use the [validated decoder](pilot/README.md) with a 16,384-symbol codec. On training data alone rank ordinary symbols by frequency and use the first 4,080 and the 16 controls at full width. Allow the other symbols half width. Construct a fixed vector per visible symbol from the training font rasters. Position each letter in its proportional cell, resample the complete symbol to a common field, remove the average and project to the leading 128 directions. Give each nonempty covered row norm one. Blank, undecodable and unsupported symbols get zeros. Keep leading whitespace visible in the field.

Compare three arms from identical initial parameters and the same examples.

* **plain** uses the selected dictionary.
* **shape** adds a trainable zero-initialized linear map of the fixed vector to the learned key at its native rank. Use a factor 0.25 on this branch.
* **permuted** has the same maps, with a fixed random permutation of covered keys within the frequency strata, separately for single Han characters and other symbols.

The update is summed before dictionary expansion. Fold each learned contribution permanently into its raw key matrix when exporting. Check that the resulting dictionary and the full vocabulary logits agree on an authentic input. All three mechanisms have the same deployed parameter count. Only the latter two have the extra training weights.

Run 1,536 updates on 65,536 targets each, two model and order seeds 157 and 619. Reverse the arm order for the second seed. Draw complete 1,024-target blocks from each training pool without replacement, in proportions 2/8 MiniMind, 3/8 Chinese Wikipedia, 3/8 English Wikipedia. Use BF16, AdamW, 128 steps of linear warmup to 0.0007 and cosine decay to one tenth, on the two RTX 4090 D cards. Limit each GPU to 14.6 GiB allocated, host to 12 GiB with swap disabled and the comparison to two hours. Record all learning curves. Keep the last checkpoint per run.

Compare development loss in nats per token, equally weighted across the three complete-block cohorts. Use the shape branch in the primary training run only if both seeds beat both alternatives and the average improvement over plain is at least 0.003. Otherwise keep plain. After committing the decision report test loss, single Han vs other symbols, parameter counts and per-run speeds. The three training sources are reused in the full fit. Reset all pilot parameters.
