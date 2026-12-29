# One answer or none from an entire page

On 128 English and 128 Chinese passages, a reader trained to balance all locations against a single empty answer outscored the [previous reader](../paired-support/) by **15.23 percentage points in each language**. At equal supervision the new loss also beat local decisions on the English pages, all of which needed several sections. It met the criterion for comparing the two ways of learning. It failed the separate requirement for making automatic refusals a default. In particular it answered just **29 of 128** answerable English questions correctly from the clean print.

## What the reader sees

Each member of the [new selection](reserve.json) has two different questions. One has an answer marked by its publisher. The other has no answer in this passage. The model sees one question at a time with no signal that the other exists. We compare one passage per title in [QuAC](https://quac.ai/) validation and one per cause of action in the Chinese [CJRC](https://arxiv.org/abs/1912.09156) development set. QuAC questions can refer to earlier turns. We use only the current question. These are restricted pairs with known assessment and training exclusions, distinct from the publishers’ benchmark tasks. Prior exposure in external pretraining is unknown. A quoted passage from a judgment establishes only what the document says.

A window contains the question and part of the passage within 960 marks. Overlap gives every quote of at most 96 marks one owner and room for its end. An interval’s mass relative to silence is the product of the fraction of starts its section owns, a learned odds factor and the conditional interval probability. [Local and Joint](partition.md) train with different denominators but share the architecture, starting point, 162,549 questions, visual inputs and application rule. The [training](fits.md) took about 13 minutes per model on a 4090 D, starting from an existing reader. Frozen uses the earlier learned score minus its language cutoff, maximized over the same views. 8B is Qwen3-VL-8B-Instruct with the existing visual input and output interface. It gets the same page and an instruction in the specified language to quote or return a question mark. The native models infer the language. They learned from other documents in both collections. The 8B model had no corresponding update here.

## A question with an answer and one without

The [primary measurement](result.json) uses clean PNGs. Counts are per 128 passages per language. A full answer must match an annotated quotation after removing whitespace. The location test compares the set of visible marks covered by the original extracted ink against those of an annotated span. A second occurrence can match in spelling at the wrong location. For 8B we have a written answer without a comparable address. The balanced score averages correct answers and correct refusals. Both requires the two successes on one page. All nine capped responses fail.

| Collection | Method | Located | Answer | Refusal | Both | Balanced |
|---|---|---:|---:|---:|---:|---:|
| English | Frozen | 3 | 3 | 76 | 2 | 30.86% |
| | Local | 36 | 29 | 74 | 15 | 40.23% |
| | Joint | 39 | 29 | 89 | 17 | 46.09% |
| | 8B | — | 4 | 87 | 3 | 35.55% |
| Chinese | Frozen | 48 | 49 | 112 | 44 | 62.89% |
| | Local | 96 | 93 | 104 | 78 | 76.95% |
| | Joint | 95 | 92 | 108 | 80 | 78.13% |
| | 8B | — | 74 | 63 | 35 | 53.52% |

Joint improves on Frozen by 15.23 points in English (95% interval 8.98 to 21.48) and Chinese (9.77 to 21.09). This comparison changes both the data and the model. Against Local the gains are **5.86 points** (1.95 to 10.16) and **1.17** (−1.17 to 3.52). Both English methods gave the same number of correct positive answers. The net benefit came from correct refusals. In Chinese, only 12 passages needed several sections for both questions. Two needed several for one question. The intervals use 10,000 paired draws of whole passages without multiplicity correction.

## Reading and spelling

Removing the cutoff would give Joint 34 matching English proposals and 94 Chinese. Its decisions kept 29 and 92. It correctly located 46 and 97 proposals before screening. A picture of the proposed answer can be useful when the spelling is wrong, but it also requires checking that the selection addresses the question.

The [change of medium](transition.json) accounts for every paired case. On the English pages Joint answered 45 questions correctly with the passage supplied as a typed glyph stream. On clean images it kept 22 of those successes, declined three, returned ten correct locations with incorrect spelling and gave ten more wrong answers at different locations. Seven answers were correct only on images. For Chinese, 92 of the 97 successes on typed input remained correct, one was declined and four had only the correct location. Reducing the image to two thirds size, enlarging it and encoding it as JPEG gave 30 and 94 correct answers. These are rendered pages, without the skew, layout changes or missing edges found in arbitrary photographs.

## What ran a hundred times faster?

The clock covers a warm serial request from compressed image through the model and the returned stream. It includes image decoding and synchronization. It excludes the first call, loading, writing archives, serving and display. The native reader points to marks in one pass through overlapping sections, while the general writer generates its reply. Their accuracy, parameter count and permitted outputs differ.

| New clean images | Joint seconds | 8B seconds | Time ratio (95% interval) | Answer difference, pp | Refusal difference, pp |
|---|---:|---:|---:|---:|---:|
| 256 English requests | 5.08 | 275.12 | 54.2 (50.2–58.5) | +19.5 (+11.7 to +27.3) | +1.6 (−7.8 to +10.9) |
| 256 Chinese requests | 2.39 | 290.69 | 121.5 (111.9–132.3) | +14.1 (+3.9 to +24.2) | +35.2 (+25.0 to +45.3) |

Only the new Chinese pairs passed the individual speed and quality conditions. On the older 128 requests per language Joint was 139.7 and 147.1 times as fast. Positive answers were 38 and 14 of 64, against 33 and 23 for 8B. The lower limits on answer differences were −6.25 and −28.13 points. Neither clears −5. **The bilingual criterion fails for both panels.** On the full earlier clean Chinese development panel Joint retained only 36 of 148 correct proposals across 460 positive questions. Its 584 correct refusals on 587 negatives cannot make up for that loss in many applications. English positive hits on the corresponding panel rose from 1,782 to 2,251 of 4,058, with refusals down from 3,110 to 2,774 of 4,180.

The 31,612,127-parameter [Joint reader](observed-joint.json) took 4.64 s to restore and 3.46 s for its initial call. The [8B system](observed-general.json) has 8,771,167,878 parameters. It took 39.69 and 3.80 s. Peak allocated CUDA memory on the separate jobs was 327 MiB and 17.11 GiB. The complete jobs include different auxiliary panels, so whole-job energy cannot be compared as energy per request. No general acceleration or training cost ratio follows from this experiment.

## Reproduction

The [protocol](protocol.md), [learning procedure](learning.md), [source files](../../../research/reading_windows/) and [image checks](pictures.json) fix the comparison. The [first large-model archive attempt](collision.json) stopped on a name collision before storing a reply. The rerun separated the source count and output digest. Pre-scoring checks exposed one rounded log probability per trained model on the repeated 256 requests (largest difference 0.000000954), then a division by zero for a 191-mark single section in the verification code. We recorded the differences and fixed the verifier without changing outputs. All 512 repeated locations, decisions and bitmaps matched. The [joint archive](seal.json) covers every condition. The [second calculation](check.json) checked 5,120 new responses, 23,030 earlier presentations, 256 earlier timed questions and 752 intervals. Passage text, individual answers and weights remain local. QuAC is available from its authors under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

On the trained workstation use the [passage reader](../../../docs/ilm-client.md#check-a-quotation-across-a-long-passage) to inspect the actual excerpt and the spelling separately. It displays uncertainty and leaves the decision with the reader.
