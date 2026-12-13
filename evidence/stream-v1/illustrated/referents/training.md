# A small pointer for a mixed page

The prior spelling model sometimes sends the suffix 字 with a title.
The prior image pointer can ignore the one word that changes the referent
of a question. Both failures occur before a source is available to the
writer. The [comparison plan](plan.md) and
[3,584 additional requests](selection.json) precede these fits.

## The input

Compute two 256-dimensional views per glyph. One averages ink over 2-by-2
squares of the existing 32-pixel visual crop. The second uses four
64-coordinate orthogonal sign vectors at successive six-bit chunks of
the original RGBA glyph and size digest. This lets a frequently repeated
particle keep a stable identity even if another glyph looks similar.
The digest is an anonymous fingerprint with possible collisions. It is
not a dictionary, and the network must also accept previously unobserved
pictures. Use the original full resolution to return a selected glyph.

Learn a 96-wide reader with local convolution, global self-attention
and relative position information. Each token has its position in the
question or accompanying subject. Score every permitted pair of first
and last positions with a biaffine map and length term. A selection
cannot cross fields, exceed 96 symbols or continue beyond the end of
the input. Use a single softmax including all one-glyph spans. The
ordinary training loss for multiple exact occurrences is the negative
log of their summed mass. No token identity, candidate label or
dictionary membership is provided as a feature. Use the original
256-glyph total limit.

## Training sources

1. Regenerate the common [book and query examples](../question-transfer/common.json)
   from the same library with all old and new exclusions. Keep the
   original family split and existing development tasks. Drop any
   complete reserved question. Train both readers with a further
   524,288 instantiations of [the earlier teacher frames](../question-transfer/frames.json)
   on eligible training titles, a 50% subset by task size. Do not ask
   the teacher for answers or use test requests to generate examples.
2. Add 262,144 principally Chinese-character questions varying the
   adjacent words, question order, punctuation, script references,
   presence of preceding context and optional trailing explanations.
   Use the same exact questions in both fits. No complete example
   is taken from the assessment.
3. Add 131,072 training blocks. Use a pair of distinct families in each.
   Use one language per block. Vary the order, surrounding phrase,
   typographic marks, possible orders of reference and optional
   distractor words. Include English and Chinese, alphabetic and Han
   titles, and the actual historical drawings from the training library.
   Each block contains four questions. Both conditions reverse the
   presentation order for half of them. For each ordering the paired
   condition asks for both candidates, changing the role cue. The
   control selects the two roles independently with replacement.
   Alternate this assignment with equal probability for either role.
   Measure actual counts of identical role cues. Preserve identical
   padding and order between models.
4. Reserve additional paired examples from the original validation
   partition, retaining both roles for both models. Exclude old and new
   evaluation families. Include the previous missing-title filter.
   Check question hashes, input pixels and labels independently.
   The original language and visual models have prior exposure to
   these sources. Exclusions govern these two new fits only.

For a block with support for two answer spans, let d be the logit
of the left candidate minus that of the right. Add 0.25 times
softplus of minus the difference d(first request) minus d(second
request), ordered by which candidate is required, on the paired
examples only. Divide by count of all examples in a batch using one
term per member. This term cancels static additive preferences for
either candidate and for the question. It does not certify the best
of all possible spans. The control uses ordinary supervision only.
Report the joint effect of a more informative minibatch and a changed
loss. Do not attribute a difference to either part alone.

## Training and selection

Use seeds 841203 for examples and 841204 for initialization and
schedules. Shuffle within length bins, preserving the four questions
of a block together. At most 256 examples and 16,384 positions per
batch, except that the bucket limit may further reduce these. Use
three complete epochs, BF16 matrix arithmetic with FP32 weights,
AdamW at 0.001 peak, warmup over the first 4% of steps, cosine
decay to 5%, betas 0.9 and 0.96, weight decay 0.02 and gradient
norm limit 2. Select the lowest mean validation loss over these three
snapshots separately for each model. Compute language and role
metrics only after the snapshot choice. Preserve the same
[resource limits and acceptance rules](plan.md).
