# One problem, two instructions, different answers

Both questions in a family present the same decimal expression. The instruction to give the result alone changes from English to Chinese. Of 640 pairs, the Shared visual writer answered 42 correctly both times. It answered 209 correctly in English alone, three in Chinese alone, and neither question correctly on 386 pairs.

We [specified a recount](diagnosis.md) after seeing the [original totals](../retention/). Each row below contains 640 replies. A valid ending is required for each of the first four categories. Extra means a response containing the exact target as a maximal string of ASCII digits, with other material as well. Other includes the remaining valid replies. The last column adds Exact and Extra. It bounds the number of successes a reader could achieve by identifying a correct number already printed in those valid replies. The number could have appeared by chance.

| Writer | Language | Exact | Wrong bare number | Extra | Other | Failed end | Upper bound |
|---|---|---:|---:|---:|---:|---:|---:|
| Address | en | 283 | 355 | 0 | 2 | 0 | 283 |
| Address | zh | 61 | 177 | 54 | 244 | 104 | 115 |
| Repeat | en | 229 | 327 | 36 | 48 | 0 | 265 |
| Repeat | zh | 34 | 76 | 166 | 277 | 87 | 200 |
| Dense | en | 271 | 311 | 17 | 41 | 0 | 288 |
| Dense | zh | 46 | 80 | 158 | 312 | 44 | 204 |
| Shared | en | 251 | 334 | 25 | 30 | 0 | 276 |
| Shared | zh | 45 | 105 | 152 | 297 | 41 | 197 |

## Which digits went wrong?

Shared's Chinese upper bound of 197 falls short of the 251 exact English answers. Presentation matters, but selecting an existing number cannot by itself close the gap. Of 334 wrong bare English numbers, 271 ended in the right digit, 144 began with the right digit and 219 had the requested width. These categories can overlap. The corresponding counts for 105 wrong Chinese numbers were 67, 16 and 66.

| Operation | English exact | Chinese exact | Exact in both |
|---|---:|---:|---:|
| Addition | 98 | 20 | 20 |
| Subtraction | 93 | 12 | 12 |
| Multiplication | 5 | 0 | 0 |
| Division | 55 | 13 | 10 |

Each operation has 160 families. Only one of the 128 longer questions in English and none in Chinese succeeded. The [existing generator](../../../../../../research/stream_arithmetic.py) samples base operands up to three digits, while the longer test includes four-digit base operands. Derived values can be wider. The last digit can be easier than the first under this distribution, and changing formatting can change the hit rate too. These observations alone cannot tell whether learning the whole answer at once would help.

The [recount](diagnosis.json) used 5,120 previously returned replies and matched all old exact grades. A [separate implementation](diagnosis_replay.json) checked all 240 combinations of grouping and writer from the original question and answer files. A Python 3.10 import incompatibility in the digest routine was corrected before reading any scores in this analysis. Both checks ran on one CPU core without model inference. None of these constructed questions measures general mathematical reasoning.
