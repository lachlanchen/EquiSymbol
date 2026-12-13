# Asking for a picture using a different drawing

In a table of eight picture pairs, can the model return the picture
beside the sign we point to? The user supplies a second drawing of that
sign. No one gives it a character code. The model can answer with words,
pictures, a mixture, or nothing. Here only the **right original picture**
with every pixel intact followed by a natural stop earns credit.

Changing which pictures a model consults can improve its answers without
changing its vocabulary. The advantage depends on the script. In the
Chinese handwriting comparison, the new rule turned 148 errors into
correct replies and lost 87 previous successes. In the alphabet comparison
it gained 25 and lost 67. We retained the [earlier rule](../affinity/).

## A test within the visual layer

The [native assistant](../../assistant/) and its local output slots were
frozen. Candidate images kept their original descriptions for language
processing. A small network compared a query to each earlier image, with
a separate option to consult none. It could change attention to an earlier
value but could neither force nor draw the answer. The two learned
comparisons used identical draws and initial weights. One saw only four
visual similarities, their mean and an identity bit. The joint model
also saw information from the [handwriting reader](../recognition/)
before any symbol lookup. It did not consult the character table.
Two other controls used fixed cosine matching on learned features.

| Keys and queries | Questions | Original | Prior handwriting (Practice) | New handwriting (Brush) | Learned on original (Calibrated) | Learned on both (Joint) |
|---|---:|---:|---:|---:|---:|---:|
| STUST, different writers | 2,048 | 723 | 1,819 | 1,872 | 578 | 1,880 |
| Omniglot, 20 alphabets | 1,280 | 1,208 | 1,189 | 1,110 | 1,079 | 1,147 |
| Bei | 512 | 251 | 394 | 402 | 218 | 408 |
| Tie | 512 | 231 | 342 | 359 | 194 | 363 |
| Historical forms | 512 | 236 | 283 | 365 | 222 | 364 |
| Tablet signs | 144 | 14 | 21 | 29 | 15 | 20 |

Both planned comparisons refer to the same Joint outputs.
Against Practice, the change on STUST was +2.98 percentage points
(95% paired interval +1.56 to +4.35). On Omniglot the change was
−3.28 (−4.53 to −1.95), below the −1.5-point retention criterion.
Against Calibrated, Joint gained 63.57 points on STUST and 5.31 on
Omniglot. Fitting the comparison on the original features alone was
particularly poor for Chinese. On the 800 earlier reading questions,
Practice and Joint each scored 637, with 11 changes in either direction.

We required a second correct answer after moving just the values
to different keys, and a third after moving both members of every
pair. Practice and Joint respectively passed all three versions on
1,527 and 1,723 STUST questions and on 1,156 and 1,085 Omniglot
questions. When the **same image** served as both query and key,
Joint scored 1,972 and 1,280. The difference matters when a glyph
has no keyboard representation. Images can travel unchanged even if
the model fails to associate two real examples of the same sign.

## Evidence and limits

The [source protocol](material.md) and [analysis plan](plan.md)
specify the table construction, exposure and acceptance rules.
The [evaluation manifest](evaluation.json) counts key labels, classes,
recordings and repeated use within collections. There were 13,940
distinct input images for the tables. The 800 images in the published
[Omniglot challenge](alphabets.json) were excluded. This is a different
task with reused alphabets and controlled prompts. Historical and
handwriting materials overlap earlier evaluations. Labels need not
identify an unambiguous reading of an inscription. Resampling whole
tables or alphabets leaves uncertainty about transfer to new works.
Every input was already localized. This comparison says nothing
about automatic segmentation.

The [training material](training.json) took 29.9 seconds to prepare on
one CPU. Each [fit](fit.json) used 8,192 updates of 128 queries sampled
from the same banks. Preparing features and training both comparisons
took 37.0 seconds on one RTX 4090 D, peaking at 2.78 GB allocated.
Each learned comparison has 961 parameters. The Joint features use
264,864 original and 1,609,518 handwriting parameters in addition
to the language model and its adapter. The second camera's state
occupies 6,466,424 bytes. The joint comparison needs 4,300 bytes.
The [five-condition run](freeze.json) took 173.9 seconds including
preparation. Across the 20,032 table requests, batched emission after
preparation took 24.4 seconds for Original and 25.2 for Joint.
The [independent replay](verification.json) reconstructed every table
question and checked 104,160 replies and 28 paired intervals against
the [measurements](result.json).

[Visual score](../../../../radial/stream_visual_match.py) ·
[Properties and collision limits](../../../../research/formal/StreamVisualMatch.lean) ·
[Training](../../../../research/train_stream_visual_match.py) ·
[Generation](../../../../research/emit_stream_visual_match.py) ·
[Independent check](../../../../research/check_stream_visual_match.py)

The Chinese handwriting data set is provided by Dept. EECS, Southern Taiwan University of Science and Technology. We wish to express our gratitude for their contribution.

本論文所使用之中文手寫字集，由南臺科技大學電子系所提供，謹此一併感謝。

[STUST](https://scidm.nchc.org.tw/dataset/stusteecs_chinese_mnist)
is for noncommercial research under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Original rights and restrictions also apply to the
[other collections](../recognition/). Images and individual replies
remain local.
