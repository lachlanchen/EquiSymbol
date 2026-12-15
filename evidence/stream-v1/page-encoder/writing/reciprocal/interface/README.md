# Does a writer continue from a saved picture?

The two [compact writers](../) answered the same English and Chinese questions with two arrangements of the names, at a limit of 48 actions. For each original request we kept its first action as a picture with a boundary. Replaying that prefix reproduced all four uninterrupted suffixes. We then substituted a coloured drawing with no spelling. Both Chinese suffixes and the independent pen's English suffix changed. The tied pen's English suffix stayed the same.

| Pen | English, expected Tom | English, expected Lee | Chinese, expected 小周 | Chinese, expected 小李 |
| --- | --- | --- | --- | --- |
| [Tied](tied/replay.json) | [the lake](tied/en/intact/answer-000.png) | [Tom](tied/en/switched/answer-000.png) | [limit](tied/zh/intact/answer-000.png) | [limit](tied/zh/switched/answer-000.png) |
| [Independent](separate/replay.json) | [Lee](separate/en/intact/answer-000.png) | [Tom](separate/en/switched/answer-000.png) | [limit](separate/zh/intact/answer-000.png) | [limit](separate/zh/switched/answer-000.png) |

All eight questions missed a complete correct answer. On both English examples the independent pen named the *other* student. A model can respond reproducibly to the image of its own last action while making the wrong decision about a person. The [whole-glyph writer](../../whole-ink/interface/) answers the same questions with a different motor and a 128-action limit.

[Recorded procedure](plan.md) · [Inference code](../../../../../../radial/write_cursive.py) · [Reproducer](../../../../../../research/verify_write_cursive.py)
