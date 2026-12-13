# Learning endpoints on the rendered shelf

The [panel](selection.json) fixes 170 fresh families with 340 questions
for the [quotation comparison](plan.md). The [title study](../illustrated/address/)
sets its own model choice independently. The two new quotation readers see
only a question and a page of glyphs. At output the two endpoints address
the unscaled source cells, including colour, transparency and marks with no
text assignment. This experiment concerns visible, single-line fields. A
document detector or an upstream renderer has already provided cell order
and physical line breaks. The original lexical shelf supplies both inputs
and supervision for learning.

## Data

* Use the training shelf and the family split and exclusions of the
  title reader. Exclude exact evaluation prompts by their digests. Use
  complete pages of at most 2,048 positions and questions of at most
  256. Keep an unabridged, nonempty field on the first occurrence of
  each (source title, field name) per head. Give priority to questions
  that can be resolved without disambiguating duplicate headings.
* Randomize eligible fields per head and keep up to two, alternating the
  question language when two are available. Vary the position of the
  head, the source and the field name. The requests are controlled.
  Synthesize no field values. Keep all available source types. Never
  pass gold coordinates, authors, values, Unicode identities or field
  names as features. Report exclusions, distribution by source,
  coverage and exact source overlaps. Calibration uses only the held
  training-shelf families.
* Cache identical visual cells by a dense address during training.
  Rebuild the address book from the training shelf. Check exact pixels
  and the supplied coordinates before training. The address numbers
  have no learned embeddings. Fit and calibration share the same fixed
  renderer. No test images are needed for training or calibration.

## Probability and representations

Use normalized ink on a 16 by 16 grid, physical positions and distances
from line boundaries. A local residual network with dilations 1 through
32 and cross attention from the page to the request has hidden width 64.
For each displayed page cell the treatment also sees the longest exact
match of contiguous pixels anywhere in the question, beginning or ending
at this cell, clipped to 32. Distances are measured in glyphs. The
control receives zeros on these channels. Hold network size, initial
tensors, supervision and order fixed. Random seed 74021.

The first categorical distribution selects any nonbreak cell on the
page. The second selects a last cell on the same line, from the first
chosen position through the last position of the line inclusive.
Train with the negative log of their product. Use the same end logits
for all starts with a separate normalization for every allowed suffix.
At inference maximize the joint probability over all such pairs. Resolve
ties by earlier first, then earlier last position. Do not force the
selected span to reach the end of a line or match a dictionary word.
Return exactly that slice and its computed probability. Refuse malformed
requests and empty sources. A good answer to a different question
cannot remedy a failed trial.

## Training and budget

Group by page length and bound padded positions per update to 32,768
with at most 128 examples. Shuffle examples and batch order each epoch.
Three epochs per reader, AdamW (0.9, 0.95), weight decay 0.01, peak
learning rate 0.0015 after a linear 5% warmup and cosine decay to 0.00015,
clip gradients at 1. Use FP32 master parameters and objective, BF16 matrix
products in training. Evaluate FP32 log loss after every epoch. Keep
the lowest mean calibration loss (earlier first in a tie). Prefer the
model without the equality feature on a tie between treatments. Seal
both models and this choice before generating the comparison. Do not
select by the altered-page result. Stop on a nonfinite loss or gradient.
Retain the [registered ceilings](plan.md). Freeze measured dimensions,
corpus hashes, code and order before either fit. Preserve outputs including
abstentions for paired assessment.
