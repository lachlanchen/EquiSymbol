# Changing the question on the same passage

[Instructor](protocol.md) · [Projection](alignment.md) · [Transfer design](student.md) · [Signals](signals.json) · [Trial](trial.json)

On 335,002 training questions, the large text reader found a correct physical span on 164,685. A four-glyph proposal at the first position found 530. This comparison qualified the training signal. The instructor made frequent mistakes, including on questions asked about its own training domain. Results here concern the availability of supervision. They cannot measure a visual reader’s generalization.

| Training collection | All | Within 512 positions | First span correct | Mean mass on retained routes |
| --- | ---: | ---: | ---: | ---: |
| SQuAD | 57784 | 57784 | 45613 | 95.6% |
| CMRC | 9608 | 7914 | 2864 | 62.6% |
| DRCD | 20537 | 19062 | 12252 | 61.9% |
| NewsQA | 70116 | 70116 | 19194 | 77.2% |
| NaturalQuestionsShort | 95757 | 93304 | 39481 | 64.8% |
| HotpotQA | 59946 | 59946 | 38938 | 79.1% |
| AdversarialQA | 7068 | 7068 | 1621 | 63.5% |
| DuReader | 14186 | 13480 | 4722 | 30.9% |

The strongest 64 legal routes retained 73.85% of the mass on average. The median was 84.32%, and the minimum 1.58%. There were no within-question duplicates among retained physical intervals. Across 44,494 aligned question pairs the projection produced 1,423,542 nonzero differences with mean squared length 33.54. The visual training course still includes the other 1,348 pairs and all 6,328 questions without a projected view.

The instructor ran for 498.98 s on one RTX 4090 D. Its complete measurement including loading and verification took 511.12 s. Coordinates and transferred signals occupy 1,487,896,100 bytes locally. The reader has no need for these files at inference.

## Training feasibility

All three continuations passed the two stress batches and the reset check. All 16 low-rank factors were active. The predictor had nonzero gradients on both complete paired batches. The matched control and three readers all start from the same visual signature. They train 1,339,874 parameters on the inference path. Change also trains 32,768 scalars for predicting the instructor, discarded at inference. The largest measured device allocation was 7.70 GB. Forecasts for 20,954 updates were 528, 532 and 531 seconds. The complete feasibility trial took 28.16 s. Training and evaluation costs are reported separately.
