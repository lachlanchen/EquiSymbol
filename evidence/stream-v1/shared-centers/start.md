# Hold the starting point fixed

The first open reader persisted a digest of its initial state and the final tensors. Its Lloyd updates add floating contributions to centres with a CUDA scatter. Even at a fixed seed, a replay of those sums need not yield the same last bit. The two controls need a common starting state that can actually be restored.

Before the first evaluation, commit to one matched parent fit on the same four-pass schedule and archive the initial tensors before its first update. Restore that file for each control. This preserves exact nonlexical initialization and lets the stroke comparison use the identical initial model digest. Report whether the archived start equals the first open reader's digest. Retain the original web model for the public trial and separately report its PyTorch and WebAssembly results. Compare both controls to the matched parent regardless of which parent scores better. This is a replication for numerical control, with neither parent selected by performance.

All other rules in the [original plan](protocol.md) remain fixed. The three matched fits together with this start fit the 2 GiB budget. The first release and all four sets of predictions remain distinct.
