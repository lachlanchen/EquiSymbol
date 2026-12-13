# Can one visual memory preserve two kinds of handwriting?

On [the same 8-row questions](../README.md) the frozen atlas comparison
supplied 1,208 of 1,280 Omniglot values but just 723 of 2,048 STUST
values. The handwriting feature supplied 1,110 and 1,872. The learned
combination lost 42 alphabet replies against the prior handwriting
rule. This follow-up tests a different place for learning.

## One change to a causal language model

Leave the 79.52M model, its interleaved memory, ink features and
all visual and text actions in place. At each image occurrence, compute
two normalized distributions over **strictly earlier** visible
occurrences and a null, using the Original and Brush cosine matchers.
Learn a convex mixture of these distributions for each query. A single
gate sees the normalized original and handwriting coordinates of the
query, the 14 proposed styles and summaries of the two distributions.
It sees no label, dataset name, slot number, row number or answer
mask. A blank query has null attention. Apply the old five causal taps
to the resulting weights. Keep the original appearance in the input
and feedback paths. No character prototypes or page index.

The gate is a two-hidden-layer perceptron of widths 32 and 16 with
SiLU and a final scalar. Limit the mixture to [0.01, 0.99]. Train
against the negative log probability of the actual match or null
under the mixture, with both previous matchers frozen. Use the
[earlier banks and draws](../training.json) exactly, seed 841401 for
the gate. Use 8,192 updates of 128 queries, AdamW at peak 0.003, 256
warmup steps, cosine decay to 5%, weight decay 0.01, norm limit 4.
Use the terminal weights. Compare an equal mixture with exactly the
same two descriptions and no learned gate. This is related to
[adaptive mixtures of local experts](https://doi.org/10.1162/neco.1991.3.1.79).
The mixture controls access to previous pictures. Its local likelihood
bounds need not transfer to the final language output.

## Test and decision

Seal all [original prompts and interventions](../evaluation.json)
under both methods before comparing the new replies with the
[five archived systems](../freeze.json). Keep all 20,032 image
questions and 800 modified reading questions per arm. Test full
actions and original RGBA, committed picture and end, row shifts,
rotations, exact keys and three-condition conjunction as in the
[original plan](../plan.md). Report the average brush weight for
the final image cue per collection, before generation. Inspect the
frequency of disagreement and the proportion of attention allocated
to null. Where earlier images are absent, include the null result.
Verify original and brush retrieval against their separate unmodified
causal implementations.

Use 10,000 paired 95% percentile resamples with PCG64(841402), by
alphabet on Omniglot, by original table on the other pairings and by
the earlier grouping for reading. Offer the terminal mixture only if

* all original [optional-use conditions](../plan.md) hold, using this
  candidate throughout,
* the lower limits for its differences exceed −1.5 percentage points
  relative to Brush on STUST and Original on Omniglot, and
* it retains the earlier exact-query control in both sets as defined
  in the original comparison.

A contribution from the learned gate over fixed averaging requires
a positive lower limit on one primary collection and a lower limit
above −1.5 points on the other. Otherwise keep the earlier controls
and separate the negative result. Do not change the default on this
panel alone. The earlier outcomes motivated the method. The new
numbers on these images cannot demonstrate independent generalization.

For a subsequent transfer check on a different script source use
only the four sealed test components of the [Hán-Nôm image
study](../../../ancient/manuscripts/plan.md), after the detector
releases are complete. Reserve those questions separately before
a single such inference. Never update the gate on them. The
[original rights and acknowledgments](../README.md) and the
one-4090-D, 18 GiB device, two CPU, 16 GiB host, zero-swap,
90-minute training and emission limits apply per phase. Checks
use one CPU, at most 5 GiB, no swap and at most one hour each.
