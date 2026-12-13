# Which glyph did the question ask about?

A reader that understands “the earlier one” must change its answer
when those words change to “the latter one”. It should also follow
the drawing when two pictures trade places. In the
[earlier evaluation](../question-transfer/), spelling the search term
gave 183 complete Chinese answers out of 256. On two requests with
the same two title candidates and different references, it identified
both in 0 of 128 cases. A visual span reader reached 64. We test whether
the training questions themselves underspecify this relation.

## Intervention

Train a small neural reader that returns a contiguous range of input
positions in the question or its subject. The interface must allow
the selected range to contain pictures with no accepted reading. Save
the original pixels independently of whether a dictionary page opens.
Train in paired examples. Change just the phrase that refers to a
picture, change the drawings without changing their roles, or embed
a name or an unfamiliar image in a new question. The supervised
output for a training example is the location of the intended
subject. Language, question category, name boundaries and desired
number of pictures are unavailable at inference. No fallback based on
particular words, no regular expression for the answer and no test of
each span for a dictionary hit. Give one proposed lookup key to the same
frozen illustrated writer. Retain both the original writer and the
[earlier transfer reader](../question-transfer/training.md).

Use equal updates, initialization and minibatch sizes for the two
new readers. The control gets independent target selections instead of
the paired change of role. Bind the full contrasts and optimizer before
the fit. Keep all writing and free generation outside the locator.
Do not fit or select checkpoints on any of the evaluation cases.

## Source reservation

* Keep all 1,650 earlier cases, including both search strata, actual
  query wording from DuReader, the competing choices, replacement,
  English origins and questions with a drawing. This is a repeated
  test. Preserve the five archived sets of answers and compare to the
  unchanged spelling and prior transfer readers. Exclude the old
  blocked requests and families and the demonstration about 水 from
  all new training. The demonstration is an engineering check.
* Select up to 256 **additional** one-character families with Mandarin
  and definition, origin evidence and two available stages in the
  original image library. Use the same stage rules as the preceding
  typed cohort. Exclude the earlier evaluation exclusions, all
  families of 山人日水明馬马保鸟鳥, and any repeated output pixels within
  this additional roster or against the earlier transfer panel. Prefer
  families in the earlier development partition, then training families.
  Within a partition sort by SHA-256 of `illustrated-slot-1/` plus
  the title. Block the new families and exact requests from new fits.
  Use consecutive pairs and drop the last family if unpaired.
  Require at least 64 pairs for the main comparison. Disclose prior
  exposure for the original writer and the earlier locator. This is
  a new question test on an existing library.
* Use one previously unwritten Chinese and one English request per
  family, asking for the name, pronunciation and two pictures.
  Independently change the order of the requested stages, leaving the
  subject unchanged. Use each pair as two candidates in both languages.
  Change the reference and exchange the positions of the candidates.
  Test this with typed names and with the actual drawings from the
  library in place of the names. For the drawings **do not supply**
  the labels or transcriptions. Require the selected picture to be
  exactly right. A page lookup, transcription or a fixed first-picture
  answer is unnecessary for this raw picture task. Include a direct
  same-role image replacement. Use the same drawing and text stream
  as the application. Reserve the wording and actual source addresses
  before any fits. Controlled questions establish neither open-domain
  comprehension nor accuracy on naturally scanned pages.

## Measurements and decisions

Record the final selected pixel span, raw emitted tokens and pictures,
page identities, prices in time and storage, valid termination, and
label and citation outcomes. Credit a complete illustrated answer under
the earlier criteria. Report both requested stage orders separately
and their conjunction. For two-subject questions count all four
changes correct for each language, type of input and pair. Keep
question-only and whole-answer results separate.

The new paired reader can be offered as an option on the strength of
a positive lower 95% limit against spelling for additional Chinese
illustrated answers with the original stage order, a lower limit above
−3 percentage points in English, and at least 90% complete sets of
four for the new reference contrasts separately in both languages and
input types. For the returned-picture contrasts the comparison is
between the two trained visual readers. Use the literal range chosen
by each reader before lookup. The respective controls for the earlier
questions are the better **aggregate** title accuracy of spelling and
the prior Qwen-frame student within each of listed search, unlisted
search (higher is better for identifying the missing term), DuReader
and English origins. Allow at most five absolute percentage points
loss against each of these four baselines, and no increase of more than
two false page returns on the 128 unlisted requests against the student.
Do not replace the application default on those results alone.
Evidence for the training change requires a positive paired lower
limit against its matched control on the complete-set rate averaged
within each new pair across the four contrasts. Failure leaves the
previous defaults and is reported. No selection by test accuracy.

Use paired whole-pair resampling (10,000 draws of the additional
pairs, PCG64 seed 841202) for all new differences and cluster by
the original unit for older contrasts. Treat identical page and
question requests as one physical call to the frozen writer, with
a pointer to the resulting emission. Report repeated exposure,
source overlap and failure modes. No comparisons with previous
methods on unsupported input types. At most one RTX 4090 D, 20 GiB
allocated, two CPU cores, 16 GiB host RAM and no swap for up to two
hours per fit or generation pass. Source and scoring passes have
one core, 5 GiB and no swap for 90 minutes. All private examples,
receipts identifying restricted sources and weights stay local.
