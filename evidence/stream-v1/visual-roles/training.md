# Teaching a reader to choose between a word and a drawing

[Question design](protocol.md) · [Population](mixed.json) · [Course](course.json) · [Initial check](trial.json) · [Adapter](../../../equisymbol/visual_roles.py)

A reader of illustrated material needs to return a word even when an unrelated picture appears nearby. In the opposite case the answer might have no spelling. We gave the two types of answer the same set of possible addresses. Each question names the information sought but does not specify whether to return a word or a sign. The medium is determined by the observations at the selected positions.

The course retains all 335,002 training questions. It includes 45,842 two-question groups and 243,318 single questions. The changed pages present 753,471 drawings in total, of which 447,287 are distractors. The counter records 179,036 replacements of answer roles. A page can contribute to more than one question. Replicas of the same source share the question, structure and original wording. These counts measure training exposure, not distinct ancient signs. Both schedules have 10,791 updates per traversal and three traversals, with the same order within each traversal.

## Checking the update on real pages

The first check stopped before any update. At initialization, an adapter whose residual output is zero was expected to reproduce all the original scores bit for bit. GPU sums over marks within words and over possible endpoints can have different addition orders. On the repeated check, two ordinary calls to the unchanged reader differed by as much as 0.000003815. So did the ordinary comparison with the zero update. Both chose the same answer locations. With a fixed reduction order every score agreed exactly in both comparisons. The original condition remains strict for this test. No score tolerance is used as a substitute.

Separate temporary copies received gradients and 142 actual updates per objective. Peak allocated GPU memory was 9,556,274,688 bytes for Direct and 9,580,938,752 for Predict. The backbone remained frozen. Direct trained 295,392 parameters. Predict trained another 147,840 parameters to recover the latent feature of the original word. The latter projection is never used for reading. The trial copies are discarded before fitting.
