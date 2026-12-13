# Does the model recognize the answer behind an arbitrary letter?

The original [single-letter test](../choices.md) measured compliance along
with content. The selected native assistant answered only 900 of 20,676
questions correctly under both orders. MiniMind 3 often started a full
explanation and exhausted eight positions. Neither failure says how the
models rank answer labels when the reply format is fixed.

## Supplement registered after those results

Keep all original questions, labels, truncation budgets and both chat
templates. Restore the same independently trained 79.5M ordinary assistant
and the same [MiniMind 3 SFT](https://huggingface.co/jingyaogong/minimind-3-pytorch/tree/edba70ec15e06bc4280fbb96ac3383d73a7eab91)
checkpoint. No adaptation, demonstrations or evidence calls. No prior
answer is prepended. Use each of the n cyclic orders for a question with n
choices. Ignore the reference index when scoring. Give both models all
the legal answer spellings from A through the last option. Score each
spelling under its complete vocabulary after the real prompt.

1. Measure the unconditional probability of generating the legal spelling
   followed by that model's EOS. No whitespace. Score every token if a
   letter takes multiple tokens. Keep the spelling loss without EOS too.
   The minimum joint loss in the original order is the single-order
   comparator. Report the rotated comparator, first-position preference,
   probability mass of all these stopped answers, and the matched counts
   on the questions where all prompt variants fit both models.
2. Aggregate by the identity of the **option**. Average the negative log
   probabilities including the stop over every cyclic order. Each
   candidate is assigned each output label once, so fixed additive label
   biases contribute equally. Report the count of order-wise top ties.
   A tie after aggregation uses the earliest index in the input file.
   Do not treat ties or tie breaking as invariant predictions. Report
   the unstopped calculation as a diagnostic only. Verify the original
   two prompts exactly and independent unbatched scores on the first
   question of each collection. Keep all output vectors and request hashes
   private. Freeze all scores before the reference join.
3. Count a match against any publisher-correct index, including the
   duplicated C3 option. Show results separately for the six collections
   and the unweighted mean of their rates. Report differences between
   models under the same cyclic score and within each model against
   the original order. Follow the same paired cluster units and use
   10,000 resamples, PCG64(523121), percentile 95% intervals. Require
   both positive lower limits in each of the six collections for a claim
   of consistently better discrimination under cycling. Otherwise report
   the directional evidence with all losses. Compare with chance and the
   original option-text continuation scores. The controlled output
   alphabet and repeated passes do not measure free language generation.
   Do not replace the direct chat decoder on this evidence.

The source is a reused panel. The two systems differ in data, model size,
training and tokenization. Their test exposure can differ. The result
cannot establish an efficiency advantage for the visual representation.
Report actual repetitions, scored tokens, parameters, device memory
and wall time on the same card. One GPU owner, 4090 D, FP32, no TF32,
at most 18 GiB allocated, two CPU cores and 16 GiB RAM with zero swap for
up to 90 minutes in total. Preparation and scoring each have one CPU,
5 GiB, zero swap and up to 30 minutes.
