# Can a reader point to a word in a line of ink?

The [illustrated author](../) directs a short answer correctly on a
[formal prompt](../result.json) but reads the index term 水字 instead of 水
in a [browser question](../../desk/camera.md). Test a replacement for that
first pass only. Retain the full source, original optical reader, single
exact lookup and learned answer decoder. Never split a head by a punctuation
rule, fill an absent sign from a list, inject an answer, use a search engine
to rectify a title, or choose a second page on a miss.

## Three readers

1. The released author predicts text pieces including a stop.
2. A small neural reader sees one 16 by 16 ink summary per source cell.
3. The same architecture sees four signed orthogonal 64-dimensional
   blocks per cell, selected by a fixed hash of its size and complete RGBA
   pixels. Equality of cells is available, proximity in stroke space is lost.
   Different addresses differing in d blocks have squared distance 2d after
   per-block normalization. The product is **not** equidistant globally.
   Count feature collisions. Positions and the underlying pictures remain
   distinct even on collision.

The two readers have identical parameter counts, initial tensors, sample
order and budget. Train on a single continuous piece of the question or
the supplied subject. Normalize jointly over pairs of boundary positions
within either sequence and marginalize duplicate occurrences. No Unicode
classes, optical hypotheses or vocabulary IDs may enter these logits.
Preserve original pixels through prediction and recover the title after
selecting the span. Record failures to translate a span to an index term.
A photograph may have a whole-image optical reading. No optical update
or new knowledge enters this comparison. If a span is used elsewhere
without a transcription, its selected pixels must still be recoverable.

Compare the [pointer formulation](https://arxiv.org/abs/1506.03134),
[span reading](https://arxiv.org/abs/1611.01603) and
[language from pixels](https://arxiv.org/abs/2207.06991). Here separate
addresses identify a physical string, including out-of-alphabet strokes.
The span models operate on a presegmented stream and need the previous
detector for raw photographs.

## New questions before fitting

Use all 128 families held for a later intervention in the original
[reservation](../panel.json). Never use the response keys to form prompts.
Use four evenly crossed sets of 32 (English or Chinese by original or
reversed stage order). Use different phrasings and no quotation marks or
explicit field labels around the requested character. Each question asks
for the pronunciation, both pictures and an account. The primary input is
a single typed sentence. Repeat with the associated historical drawing
and no explicit head. In a further locating control ask which of two
explicit characters to consult, swapping the instruction while keeping
both characters in the same order. These latter controls and the English
lexical panel below are **title only**.

From the same shelf's earlier family-separated development pool, take
128 distinct families with English history records, printable alphabetic
titles of 3–24 ASCII letters and an unabridged origin. Use the smallest
SHA-256 ranks of the normalized head with prefix `spot-en-v1/`, taking
one per family, alternating question language. This pool was available
to the earlier author's calibration. Exclude those families even from new
calibration. Do not claim that a pretraining corpus or an indexed shelf is
unfamiliar. Keep test content and actual responses local. Publish aggregate
counts and cryptographic commitments. Require all 128 families per set.
Freeze precise prompts, samples, optimizer, dimensions, selection, cost
ceilings and training data before the first update.

## Tests and decision

For the first request score the literal head and the entry actually
consulted. For the two-character prompt measure how often both instructions
select correctly. For the complete answer retain the [existing measures](../training.md)
for natural stop, correct name, marked pronunciation, both pictured forms
in requested order and source-grounded citation. Read the emitted pictures
back through the code. Keep all requests, including missing consultations.
Each answer is generated from the actual consultation. An identical document
and prompt with an identical frozen author may reuse one emission if its
identity is logged. Inspect the first four cases per condition for errors.
Report uncertainty for family-paired rate changes with 10,000 percentile
draws of PCG64(20270103), and report both languages.

Choose one span reader on calibration span log loss, ink first in an exact
tie. Measure both variants against the prior author. Adopt that reader
for illustrated questions only if both primary direct-title and direct
complete-answer gains have 95% lower limits above zero, the grounding
gain has a lower limit above minus five percentage points, and the lower
limits for photographic complete answers and English title accuracy exceed
minus five points as well. Require a strict majority of complete direct
answers. A stroke advantage requires a positive paired lower limit over
the codes on the direct complete-answer measure. Failure keeps the previous
default. Report the span costs apart from the backbone, image processing,
page access and whole response. This test cannot establish cheaper general
conversation. Preserve a working standalone span reader on either outcome.
