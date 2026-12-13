# How much visual state does a language model need for a match?

The [source plan](material.md) asks for a value from a row cued by a
second drawing. The [old comparison](../affinity/) used one constant
scale and one fixed cutoff for every pen, alphabet and document.
Changing the embedding fed to the language model also changed answers
to unrelated reading questions. Here we learn only which previous
pictures to consult.

## A local change to the memory

Freeze the native 79.52M assistant and its [interleaved
adapter](../../local-vocabulary/). Keep its original 512-dimensional
image descriptor for input, feedback and language content. At position
i, compute a log weight for each strictly earlier image j, add a single
null weight of zero, then apply softmax over that set. Use the existing
five taps into past states, learned transfer, decoder and feedback with
all vocabulary and local actions available. No class name, transcription,
archive ID, expected answer or role column goes to the comparison.
A physical drawing enters one local slot across repeat occurrences.

Test five rules on the identical inputs.

* **Original** uses the vocabulary writer's frozen four-view features.
* **Practice** uses the previous calligraphy comparison without touching content.
* **Brush** substitutes a 128-coordinate visual activation for comparison
  under the same cosine scale and cutoff as Original. Use the new
  [additive reader](../recognition/dictionary.md) if authorized on
  development, otherwise the selected dense one. Do not consult its
  character table or its confidence cutoff. Never select by test accuracy.
* **Calibrated** learns a scalar from the four original per-view cosines,
  their mean and physical identity.
* **Joint** adds six features from the frozen handwriting camera. Use
  normalized dot products of the first 32, 64 and 128 handwriting
  coordinates, the dot product of the two writing-style distributions,
  and the smaller and larger peak style probabilities. No address
  lookup is needed. The effect of Joint relative to Calibrated measures
  the contribution of the extra activation under matched training.

The learned scores use two hidden layers of widths 32 and 16 with SiLU
and a final scalar. In Calibrated supply zeros for the six absent inputs.
Use identical initial weights. Distinct blank cells are never matches.
The null weight gives a model of whether a comparable predecessor is
present. It does not prevent the language writer from choosing a picture.

## Matched training

Use only the 25 original fit alphabets from Omniglot, the fit signs on
31 clay tablets and the original character training sources. For the
last collection take the authenticated historical shapes and all modern
fit drawings in separate banks. Use the first 65,536 per bank in a
seeded random permutation, retaining the visual recordings and their
original labels. Respect the prior source filtering. No held materials
from any of these corpora enter the bank. Keep predicted text and the
new character vocabulary out of the comparison.

Choose one of these four banks per step in rotation, an alphabet
within the first bank, and distinct labels within each training problem.
Use up to 16 candidates per query. Select one query and a separate
recording of its label for 5/8 of cases, repeat the exact drawing on
1/8, and omit the matching label on 2/8. Draw negatives from the other
labels uniformly, then one recording per label. Draw positive identities
uniformly among repeatable labels. The position of the match is random.
Learn the candidate or null by cross-entropy. Use first 8,192 updates
of 128 queries, AdamW, peak 0.003, 256 steps of linear warmup and
cosine decay to 5%, weight decay 0.01, clipping at four. Seed 841102.
Use the two terminal states regardless of training loss. Record the
exact draws and counts. This is related to
[Matching Networks](https://arxiv.org/abs/1606.04080) and
[Prototypical Networks](https://arxiv.org/abs/1703.05175).
Here the output is the model's free completion given visual context.

## Primary and diagnostic comparisons

For each panel report the original free answers, and the conjunction
of success on the original, shifted values and rotated rows. Keep the
exact-key condition separate. Use the eight questions per table. Hold
out the images and grades until training ends. Compare Joint with
Calibrated and Practice on the unmodified input, using 10,000 paired
whole-cluster replicates with PCG64(841103), equal weight per question,
percentile 95% intervals. Resample by alphabet for Omniglot and by
table for the other collections. Report each individual alphabet and
writer-ID aggregate. Character reuse of values, hands and forms across
tables can remain. These are fixed-model, marginal intervals.

Propose Joint as an **option** only if the lower limits against Practice
and Calibrated both exceed zero on STUST, exceed −1.5 percentage points
on Omniglot and the correct-through-three rate is at least as high as
Practice on STUST. Also require the lower limit on complete answers
relative to Practice above −2 points on the earlier 800 modified
reading tasks and no more than one percentage point loss in identical
key accuracy on either primary set. A positive contribution on both
primary sets requires lower limits above zero on both. Keep all
previous methods and defaults on failure. Report every adverse result
and do not infer character knowledge from a returned image. No feedback
to earlier studies. Count all feature weights, tables, latency and
data. At most one RTX 4090 D with 18 GiB allocated, two cores,
16 GiB host memory and zero swap for 90 minutes each to fit and emit.
CPU checks use one core, up to 5 GiB and 60 minutes.
