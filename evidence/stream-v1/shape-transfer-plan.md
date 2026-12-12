# Do visual neighbours point in a useful direction?

The [six training runs](shape/README.md) improve over the plain dictionary. The advantage of real shapes over a permutation changes sign across the two seeds. A mechanism check should separate a favourable gradient direction from a larger move or more optimizer state.

## Fixed comparison

Use the **exported**, folded 8,192 and 32,768 update states of the ongoing 13-source corpus model. Do not write to any live training asset. For each source draw four 257-symbol blocks for training and four for development from each corresponding sequence of complete disjoint blocks of stride 257. Draw without replacement by PCG64, seeds 615900 plus twice the source ordinal and plus one on development. Use the same addresses across states. These development sets include previously monitored material. They cannot serve as an independent test.

Freeze the trunk and rare expansion. Differentiate the full loss of each minibatch with respect to both input/output tables, combining them into a single vector. Compute the following matched-length update directions on training blocks.

1. Ordinary gradient descent.
2. Gradient descent on both parameters of the folded visual dictionary, with the original features.
3. The same direction after the existing within-group permutation of images.
4. A sensitivity analysis with new optimizer state, no decay and an elementwise first Adam step $g/(|g|+10^{-8})$, repeating all three conditions. Use the gradient of each map before applying the optimizer. These directions are diagnostics at one common state. The running AdamW moments and decay in the real training run differ.

Scale each **effective combined table** displacement to the same Euclidean norm 0.001. Evaluate the directional derivative on development, the cosine of the training direction and development gradient, and the actual change on the same four development blocks. Report first-order and finite benefits as original minus changed loss, in nats per target. For each state report all sources and the average across sources, with 10,000 PCG64 paired source bootstrap draws (seed 615920) for visual minus plain and visual minus permuted. The 13 collections differ in composition and are not independent random samples of all text. Treat intervals as sensitivity to weighting those collections. Keep states separate.

Verify the gradient formula against automatic differentiation of a disjoint synthetic fixture. Check the finite displacement, record the training inner product, and show the effect of a real shared update on a row with zero direct gradient in the fixture. Check the underlying identities in Lean. This experiment cannot select the production state or modify its training. Use one low-priority CPU, 4 GiB, no swap and one hour per state. If a memory or numerical issue prevents the comparison, retain the record and reduce the number of simultaneously live buffers without changing samples or objectives.
