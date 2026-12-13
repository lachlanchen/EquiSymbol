# Which picture belongs with this new drawing?

A user may have one copy of an unencoded sign and a table that uses
another. The [earlier writer](../affinity/) returned only 456 of 980
pictures on Japanese keys drawn by a different hand. An image from
outside the alphabet can be returned intact without a reliable way of
matching it to a different example of the same sign.

## A test of paired drawings

Use eight rows of two original images. In each row the left image is
a key and the right image is a value. Provide a second recording of
a key as part of a question in English or Chinese. Ask for the matching
value. Neither side has a text transcription in the input. A complete
reply has just the correct value image (all RGBA values and dimensions)
followed by the model's own end symbol. No option masking. A letter, a
number, the key itself or an additional explanation fails.

Keep all eight keys as queries. Each key and its query have the same
reference label and different images. Within a table require distinct
key labels and 24 different images by decoded pixel identity. Draw eight
values from the same source, from labels outside the eight keys. Values
need not have distinct labels. Choose their pairing randomly. All images
are localized already. This test measures the writer after localization.
It does not measure page segmentation or knowledge of the language.

* **Unfamiliar alphabets**. Use the original
  [Omniglot release](https://github.com/brendenlake/omniglot/tree/057f034baf2ecb8530bc5710e5a23584d2a519cc)
  at the same revision as [the first reader](../../atlas/).
  Authenticate the Python evaluation archive by Git object
  `8ccde0ed1565641f1fa8c57cdc6ff634e15fc5c1`. Exclude all 800 images
  from the published challenge by decoded pixel digest, and any exact
  background repetitions. No earlier challenge key is requested.
  Sample eight tables per evaluation alphabet, keys and queries within
  that alphabet. Exclude no alphabet by observed accuracy. Earlier tests
  include these alphabets. Rows may share classes and the same
  recording may recur in different tables. This is a new task, separate
  from the published 20-way classification task.
* **Chinese handwriting**. Use the clean partition of
  [STUST](../recognition/stust/inventory.md) after the registered
  exposure check. Use the first 256 tables in shuffled order with
  disjoint key labels across tables. Require different writer IDs
  for the key and query. These are the same recordings used in the
  separate character reading study. No test class or writing enters
  adaptation of the similarity rule.
* **Transfer checks**. Apply the same protocol to clean Bei and Tie
  records (different hands where both are identified), clean historical
  test forms with different shapes and the 30 reserved
  [clay tablets](../../clay/) with different tablets for each positive.
  Each panel is a reuse of evaluation material. Use at most 64
  tables of eight disjoint key labels per collection. Report any shortfall.
  For the tablet comparison use the original annotation boxes only.
  Label correspondence need not imply an unambiguous scholarly reading.

Use PCG64(841101), sorted source names and keys before shuffling. Make
the source tables independently of the ordering of image features.
Keep the same input questions under three further controls. Shift only
the values by one row, rotate whole rows by three, or replace the
question image by the exact key. Each test requires the corresponding
output. The question texts are controlled prompts. Require at least
16 alphabets and 128 handwriting tables for primary comparisons.
Bind separate inputs, targets, scoring and training materials before
production. Keep the case-level images, identifiers and results local.
Report actual numbers of distinct images and classes and overlap with
prior material. Existing source acknowledgments and restrictions apply.
Use one CPU core, up to 5 GiB memory and zero swap for up to one hour
per preparation or replay.

Omniglot comes from B. M. Lake, R. Salakhutdinov and J. B. Tenenbaum,
[Human-level concept learning through probabilistic program induction](https://doi.org/10.1126/science.aab3050),
*Science* 350, 1332–1338 (2015). See also
[the three-year review](https://arxiv.org/abs/1902.03477)
and the [license](https://github.com/brendenlake/omniglot/blob/057f034baf2ecb8530bc5710e5a23584d2a519cc/LICENSE).
