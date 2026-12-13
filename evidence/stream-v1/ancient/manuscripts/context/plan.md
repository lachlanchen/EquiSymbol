# Can a language model return the picture before or after an unnamed sign?

The [inventory](enrollment.json) identifies 8,785 source positions
with a usable example on another page. In 1,618 of them even a
perfect classifier over the present type bank could not name the
query as written. The [source plan](material.md) defines uniqueness,
book separation and physical exposure. Here the response is a glyph
from a continuous page. A word in the type bank cannot count instead.

## A learned displacement in the picture output law

Keep the native 79.52M assistant frozen. Start at its trained
[interleaved adapter](../../../interleaved/visual.json), using
the [per-query router](../../../handwriting/pairing/routing/plan.md)
for conventional causal taps in both new arms. Use that terminal
router regardless of its result elsewhere. Keep all the visual
encoders and both underlying comparison laws frozen. Extend the
same sign basis and local address transport up to the existing
language context of 1,024 positions. Consume ordinary text and
unnamed ink through one representation.

Continue training two copies of the interleaved weights on the same
draws. The change is a second route for picture actions in the
**output** distribution. Using the learned language state, attend
over supplied picture occurrences with a trainable query into the
existing content keys. Consult the causal visual memory at those
occurrences. Mix five possible shifts of the retrieved mass by
−2, −1, 0, +1 or +2 **picture** positions with a bypass, using
another trainable projection of that state. No offset labels, cue
position, page length, known answer type, answer position, selected
span or key flags enter the network. Drop shifted mass outside the
available positions. Return that mass, the bypass and all null mass
to the ordinary content distribution. Leave at least 1% of the
content law. Preserve the existing text versus picture gate and
ordinary word logits. Report every added parameter.

Use the original slot computation in training. For free answers
encode the occurrence law as a balanced sign field and read the
image addresses from that field. Record any discrepancy against
direct addressing and compare modes. Pass all generated actions
through the existing protected channel before feedback. Combine
the probability of positions with exactly identical input RGBA
arrays, including dimensions. One output action and a natural stop
are required. An extra word, an empty answer, an invalid action or
a cap is wrong. Greedy generation has eight decisions.

## Training episodes

Project only the training and development portion of the
[enrollment](enrollment.json). Use the original scans on their
published rectangles. Add one perturbed view per training glyph
with up to 7% boundary jitter along each dimension. Reserve the
original recorded crop as the visual question. Select a training
pair uniformly and a page view independently per example. Give
all the glyphs on the target page in published order. For efficiency
pad and bucket by length. Ask in English or Chinese for the sign
itself, immediately before it, or immediately after it. Supply matched
triples of these questions, with the same drawings and language.
For 1/8 of the triples replace the question crop with its exact
copy from this page. Do not provide the page's text or the question
glyph's reading. For 1/8 more ask using another eligible position
in place of the first when possible. The new questions use their
own original targets. The rest keep their sampled position.

Use seed 841501 and 32,768 triples, 24 requests per update, 4,096
updates total per arm, at most 8,192 padded positions per
microbatch. Supervise only the original picture and stop actions,
equal weight per action. Use BF16 dense compute with FP32 trainable
weights and objective, AdamW at peak 0.0003, 192 warmup updates,
cosine decay to 5%, weight decay 0.01, gradient clipping at 2.
Keep fixed terminal weights. Inspect validation on the 200 original
cross-page development questions in each of the three roles after
training. Do not select a comparison by its scores. Keep the earlier
writer unchanged for serving general requests. If the data gate
or runtime fails retain the previous release.

## External test

Make the page and donor selection as fixed in [the source
plan](material.md). Before opening evaluation labels for this
test seal both new fits, their control and the prior page study.
Use new paraphrases fixed in code before fitting. Alternate
language by key rank, use the same language for all three roles.
Measure separately the exact question-crop repeat. The main
comparison uses **different** source drawings of the same scalar.

Use the original manuscript detector's selected adapted view on
the full page. Use every returned crop in predicted order. In a
separate condition give the publisher rectangles. There is no
window around a reference. A page exceeding the prompt and
generation limit is counted wrong. A missing box is not inserted.
Score **one-to-one ordered matches** at intersection over union
of at least 0.5 with the reference using the original page study's
chain. A correct return must contain that box's intact physical
pixels. A question with no returned position is still a member of
the denominator. When repeating the literal key there must be an
admitted box for that key. Mark this comparison explicitly as
dependent on that match. Report the number of supplied and missing
positions, detector omissions, position identity and return
accuracy conditional on coverage, the unconditional primary
result and the three-answer conjunction.

Compare the new displaced and conventional arms and the unchanged
interleaved adapter with the same router. Include two informative
upper comparisons with the requested direction supplied: nearest
original cosine and nearest handwriting cosine, with deterministic
first ties, followed by the instructed displacement. These have
privileged access to the operation and the question location.
They are not language model answers. Report matches by role,
language, full and disjoint sets, within and outside the font bank,
and supplementary characters, including the number of actual
returns where the **answer** has no corresponding visible code in
that bank. An absent or compound annotation alone cannot prove a
symbol has no code anywhere.

Report per-book and micro scores and the mean of per-book rates.
Use paired 95% percentile intervals over books (10,000 PCG64 draws,
seed 841502). Four books support a descriptive result. The primary
measure is correct on both adjacent questions for the same key with
automatic crops. Require at least 50% on this pooled measure, a
positive difference over the unchanged adapter in at least three
books, exact transfer and zero mode disagreements to offer an
optional page function. Choose the displaced version only if it
passes and does at least as well on the primary measure as the
conventional continuation. Otherwise offer only the conventional
one if it passes. To claim a contribution from the new route,
additionally require at least two percentage points pooled and
improvement on at least three of the same books over this
continuation. A failed criterion leaves the earlier default intact.

For the separately planned eight-row transfer, within each book
take the already ranked evaluation pairs by ascending page row
and question rank. Greedily form nonoverlapping sets of eight
distinct keys. Use their following crops as the pictured values.
Require distinct physical recordings and no literal value reading
equal to any of the eight key readings. Skip conflicting triples,
leave a final incomplete set unused and report losses. Use original
reference boxes throughout this secondary comparison. Test Original,
Brush, Equal and Router on each of the eight questions and score
the returned pixels and stop. Use the bilingual prompts, value shift,
row rotation and repeat controls in the [prior
comparison](../../../handwriting/pairing/plan.md). These results
cannot decide the continuous reader release.

Retain all local records and public aggregate hashes under the
[original terms](../material.md). Each fit or emission gets one
RTX 4090 D, 18 GiB live allocator, 16 GiB host, two CPU cores, no
swap and up to two hours. Source work and grading use one CPU,
at most 5 GiB, no swap, within one hour per phase.
