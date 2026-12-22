# Predicting a reply that will never be supplied to the reader

[Local surroundings](../surround-reading/) · [Bilingual source](../bilingual-evidence/edition.md) · [Trained optical field](../conditional-ink/method.md) · [Motivation from predictive learning](https://arxiv.org/abs/2301.08243)

Our earlier small reader found and spelled 670 of 1,584 single-word answers. In the first of three fits, adding the neighbourhood improved on a matched reader that saw only the marks, from 641 to 670. Changing only the question cost 351 joint answers. Yet the 8B reader found and spelled 1,190. Is it necessary to write the answer explicitly to find its location?

We will teach a single visual network to **predict a spatial representation of the absent answer**. In a photo with several names, the target is the pattern of preferences produced when a second eye sees the right name in print. That eye sees no question or coordinates of the annotation. At deployment there is one image of the question, one photograph and no reply strip. The output is the actual evidence in its original shape. A user can also type the question or supply glyphs or content indices. Those routes must converge on the same visual question. This test of answering by quotation does not test general generation.

The registration follows the English result. It precedes any EST-VQA grading in this series. The fixed writer of the [parallel experiment](../bilingual-evidence/protocol.md) is already issuing answers. Its evaluation material and output are closed to this study until the decisions are recorded. The new learner uses none of that writer's weights or text. No new labels are acquired.

## Why a distribution?

Predicting a hidden representation and applying a decoder afterwards can change the decision. Suppose two locations are equally plausible except when a missing mark strongly favours the second. Averaging log preferences can be dominated by this rare but extreme reading. The optimal target for expected predictive log loss is instead the average of the conditional probabilities.

On an 80 by 80 lattice, let each group contain the eligible sites in a five by five square. Hold fixed the distribution within each group given by the earlier question network. Learn only how much probability goes to each group. For a particular hidden visual cue let the teaching distribution on individual sites be the arithmetic mean of

1. the [earlier Gaussian supervision](../../../research/conditional_ink/objective.py) from the original rectangle,
2. the trained field's site distribution with **only the pictured answer** as a cue, using the same frozen teacher for every training example and its photo-only logits when the cue is missing.

Prove what the best coarse probabilities are when the fine-scale distribution is fixed. Compare forward and reverse divergence. Check the exact resulting prediction against an implementation that expands every site. Give a strict example where the two choices return different writing. A theorem about these teaching distributions cannot establish the accuracy of a finite trained reader.

## Learning

Use all 19,362 training questions of the original EST-VQA projection. Reuse its trained eyes and the pinned DINOv2-S/14 model. Include the entire deployment count. All arms see the same visual inputs apart from the specified ablations. One fit per condition with identical initial weights, 18 passes, groups of 64, paired orders, identical regularisation, no validation selection or repeated seed search. Keep only the final deployed weights. Bind architecture, schedule, budgets and all losses before fitting.

* **Predict** minimises cross entropy against the hidden reply distribution aggregated over groups.
* **Reverse** reverses the divergence between teacher and student on those same groups.
* **Direct** trains the same student on the original Gaussian alone.
* **Other** replaces only the hidden answer by another training answer, keeping the original photo and annotation.
* **No scene** removes the new photograph features, keeping the original optical field and the Predict loss.

## Evaluation

Use every one of the 4,525 human questions on 4,000 original test photos in publisher order, with separate English and Chinese reporting. Include the frozen optical question field alone, all five learners and Predict with the original exchanged question. Include a further control for Predict with the new scene features rotated by 180 degrees. Freeze all choices, boxes, first-stage site indices, feedback image hashes and emitted pixel addresses for the new study before opening annotations for any comparison on this dataset. Verify responses with an independent expansion of all eligible sites and recheck exact pixel contents on the original images. If the new collector cannot run, record the failure and exclude any later rerun from prospective evidence.

Use the original [polygon criterion](../bilingual-evidence/protocol.md). One hit when intersection is at least half the area of the convex hull of both shapes. Count unanswered cases as misses. Report the continuous ratio as well. Recheck identical optical-control addresses against the parallel study. For all methods give hit counts, gains and losses, and paired intervals with photograph as the cluster and each question weighted equally. Use PCG64, first occurrence order, 10,000 draws and 2.5 and 97.5 percentiles. Use seeds 1200464 overall, 1200465 English, 1200466 Chinese. Preserve the fixed original language labels.

Require a positive lower limit for hits in **both languages** over the frozen eye and over exchanged questions for any claim of improved visual answering. To attribute an advantage to predicting the hidden reply require this also against Direct and Other, to the direction of the loss also against Reverse, and to scene information also against No scene and rotation. Report all outcomes even if the conjunctions fail. For the separate target of a compact replacement require at least 100-fold fewer network parameters, both language lower limits above −3 percentage points relative to the 8B writer's fixed combined locator, and an exact public interface check. No hard-coded questions, supplied answer options or OCR transcript. No change to the default from this study. A physically correct quote is distinct from a correct transcription.

Train and verify on one RTX 4090 D with 94% allocator allowance, one host core and 20 GiB host RAM, zero swap. One owner. Up to two hours each for cached training observations, fitting and test responses. Up to two hours each for verification, grading, recount and local CPU service with one core, 12 GiB RAM and zero swap. Report fresh, warm and repeated-question costs including the scene encoder. Record the cost of the earlier model separately and disclose unknown pretraining exposure. No private material in the release.
