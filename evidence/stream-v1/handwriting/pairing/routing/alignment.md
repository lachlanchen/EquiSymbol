# Reduction layout in the visual comparison

The first external run using [the final gate](fit.json) stopped in
the equal mixture before saving a single reply file. The five independent
causal taps missed a numerical check at absolute tolerance 0.000002.
That run did not print the maximum. Its process exited 1 after 39.240 s.
The original log has SHA-256
`5ca00dad43d9179632e712f51b01d293a0354b25c71d2c0a8ea723f1283bac51`.

The two feature views originally had stride 654 between rows.
Gathering each view independently gives strides 512 and 128.
Repack the two inputs contiguously before the same cosine reductions.
Measure the old and new components and check both new attention
arrays against the unmodified separate matchers at the **same**
tolerance. Retain the fitted parameters, test roster, scoring rules,
separate five controls and release criteria. Keep this inference
layout separate from the frozen fit code. No label reads or optimizer
updates accompany this correction. Include the failed time in cost
comparisons.
