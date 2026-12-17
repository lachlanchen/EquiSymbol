# Addressing two questions on one page

[Prespecified comparison](protocol.md) · [Reader predictions](freeze.json) · [Independent generator](generator.json) · [Correction](../../../research/reading_confirmation/questions.py) · [Byte comparison and test](../../../research/reading_confirmation/test_questions.py)

The registered unit is a question with one or more acceptable spans. The page has two such units. Both inference runs completed before any score was calculated. Their digests were `23683f65b27e29a9c77a58e24aa1db37b671f84b360ba60f595d6c8b530be76b` and `3027da4b6efdf920474da288f1b3194bb07e202f8c5ae4324f76cc309a07f748`.

The original aggregation stopped at the first article because it passed the entire nested list to a function requiring one question’s spans (36.27 CPU seconds, 840,232,960 peak bytes). An attempt to change that source in place failed the original source check (20.26 CPU seconds, peak unavailable). The selection binds the original grader. It remains unchanged.

The separate grader `questions.py` differs from the original `grade.py` by the three bytes `[j]` at the argument to `local_score`. It uses the same per-question indexing as [the preceding comparison](../../../research/visual_reading/replay.py). The reader and generator use the same question-specific alternatives. Full page reachability still uses both questions. The selection check still verifies the original files. The new result records the digest of the program that calculated it. Both prediction files, all controls, system identities and scoring criteria are fixed.

The two regression tests verify the byte difference and exercise distinct question alternatives through both page layouts.

A [separate recount](../../../research/reading_confirmation/text_check.py) read the 5,632 saved response texts directly and recreated all 88 collection-level individual and paired spelling rates. This check does not load a model or reuse the scoring functions. Source locations require the original geometric scoring.
