# A question direction can move probability without improving the reading

On 705 Chinese MLQA questions, the [fixed visual predictor](../) produced 54, 60 and 55 exact strips in three runs, compared with 52 from the [unchanged reader](../../../page-encoder/glance/parallel/). The estimated gain of 0.61 percentage points has a paired 95% interval of −0.47 to +1.65. The English result fell by 1.00 points (−3.01 to +0.94). In both languages the correct intervals lost probability. **Keep the original reader.**

## What changed

Use the [registered operation](protocol.md) on every legal passage interval of 1 through 96 cells. For each interval take the difference between its mean visible optical feature and that of the page. Multiply by the same training-only whitening matrix as in the two-choice book experiment and normalize. Add four times its dot product with the unit vector predicted from the question. All six predictors and the original reader are frozen. Each predictor runs separately. The comparison keeps the controls trained with moved target associations, as well as 2,835 erased requests on which the added term is exactly zero. No dictionary is involved.

An interval with a conspicuous appearance can receive a large shift even if its identity is irrelevant. For a set of valid addresses, the change in negative log probability in natural units is the log of the mean exponential shift over the reader's entire distribution, less that same log mean conditional on a valid address. This follows by summing the reweighted probabilities and dividing by the new partition function. Uniform offsets cancel. The change in odds between two candidate positions is bounded by a factor of exp(8) in exact arithmetic. Dividing by log(2) converts the difference to bits. A positive loss change means probability moved away from the answer.

## Held text reused for diagnosis

The three columns per condition are separate seeds. Counts require exact source position and extent. For a question with multiple accepted occurrences the loss sums their probabilities before taking the logarithm.

| Printed questions | Reader | Matched direction | Moved target during training |
|---|---:|---:|---:|
| English MLQA, 498 | 149 | 141, 145, 146 | 146, 153, 150 |
| Chinese MLQA, 705 | 52 | 54, 60, 55 | 48, 52, 50 |
| DRCD development, 606 | 258 | 249, 242, 246 | 242, 237, 240 |
| DRCD, alternate typeface, 606 | 52 | 53, 52, 53 | 52, 51, 50 |
| DRCD, earlier article exclusions, 144 | 62 | 62, 55, 59 | 59, 58, 55 |
| Two-question English, 376 | 130 | 133, 129, 132 | 132, 133, 134 |
| Two-question Chinese, 650 | 61 | 66, 65, 64 | 60, 59, 60 |

Relative to the moved control, the matched predictor changed exact accuracy by −1.14 points (−2.81 to +0.60) in English and +0.90 (−0.05 to +1.89) in Chinese. The first matched predictor gained 15 and lost 23 English answers, gained 11 and lost 9 Chinese answers, and gained 21 and lost 30 answers on the original DRCD print. Both answers on a mixed page were correct on 24 of 188 English and 6 of 325 Chinese pages before the change, and on 25, 19, 25 and 6, 5, 6 respectively with the matched predictors.

| Mean bits per question | Reader | Matched | Moved | Matched less reader, 95% interval |
|---|---:|---:|---:|---:|
| English MLQA | 4.875 | 4.988 | 5.007 | +0.113 [+0.056, +0.171] |
| Chinese MLQA | 9.900 | 10.064 | 10.326 | +0.164 [+0.082, +0.245] |

Matching the training associations saved 0.263 bits in Chinese relative to the moved control (0.188 to 0.340). Both interventions lost to the ordinary reader. The [full results](result.json) retain all variants, article screening, previous source exposures, and question erasure comparisons. Intervals resample whole articles 10,000 times with common draws across conditions and average the three paired seeds. These estimates condition on the trained models. Previous evaluations used these same pages. No official DRCD test data entered the study.

## Computation

The active predictor adds 67,009 parameters and a 34,272-parameter optical module from the paired reader. The full retained optical module includes its 3,072-weight identity projection even though only the 64-channel representation feeds the comparison. The implementation loads the paired checkpoint (319,120 bytes) and one 303,076-byte direction checkpoint, including the fixed transform, in addition to the 381,666-parameter passage reader. The six-model check shares the optical module. Across 125,819,733 non-erased candidate addresses it computed 754,918,398 direction comparisons. Generating those shifts took 89.32 seconds within a 194.63-second single-core run using the original stored logits. This excludes original reader inference. The binary64 score archive takes 6,039,347,184 bytes.

The [complete release](freeze.json) has 6,752 inputs and 40,512 new answers. [Independent replay](verified.json) enumerated spans in a different order, confirmed every answer and decoded 8,624 distinct PNGs, including the original outputs. The largest absolute difference in the added terms was 3.56 × 10⁻¹⁵ or less. The 282.81-second replay and 85.66-second assessment ran separately on a single CPU with a 5 GiB ceiling and no swap. The scripts for [prediction](../../../../../research/emit_role_passage.py), [replay](../../../../../research/verify_role_passage.py) and [assessment](../../../../../research/grade_role_passage.py) use protected archives. The [interval operation](../../../../../radial/ilm/contrast.py) and its [tests](../../../../../tests/test_ilm_contrast.py) are independent of those sources.
