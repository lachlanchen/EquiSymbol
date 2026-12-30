# How many answers to return

Changing the number of selected items improved both part F1 and the number of complete replies on questions with several answers. On the full range of questions, including those with no answer or a single answer, exact accuracy fell in both languages. Use the Parts rule for list searches where someone can inspect the result. It has no general mandate to replace the reader.

All four decisions use the same fitted [Pooled reader](../answer-sets/). Mode selects the most likely set. Parts chooses the most useful set in expected part F1, including the possibility of an empty answer. Existence asks whether a nonempty set is more likely than an empty one before maximizing part F1 over positive sizes. Required always returns some part if the page reaches the reader.

|Question population|Asked|Mode|Parts|Existence|Required|
|---|---:|---:|---:|---:|---:|
|English lists|653|168 · 46.29|188 · 52.71|192 · 54.53|194 · 56.87|
|Chinese lists|1,038|51 · 26.18|65 · 39.84|66 · 40.99|66 · 40.99|
|English, no answer|653|531 · 81.32|499 · 76.42|463 · 70.90|0 · 0|
|English, all|1,959|967 · 57.38|930 · 58.86|904 · 58.44|466 · 37.20|
|Chinese, all|2,675|482 · 32.97|436 · 45.46|445 · 47.31|445 · 47.46|

Entries give complete replies and mean part F1 in points for separate, clean pictures of the passage and question. Empty against empty earns one. The 22 and 24 unprintable list requests remain in the respective denominators. These development sets have been studied before. No new learning or threshold calibration occurred here.

## Paired comparison

The [registered decision](protocol.md) passed. Resampling normalized passages together 10,000 times gave these unadjusted 95% intervals for Parts minus Mode.

|Questions|Part F1 in points|Exact in percentage points|
|---|---:|---:|
|English lists|+6.43 [4.91, 8.06]|+3.06 [1.38, 4.75]|
|Chinese lists|+13.66 [12.31, 15.06]|+1.35 [0.29, 2.41]|
|English all|+1.49 [0.55, 2.39]|−1.89 [−2.86, −0.96]|
|Chinese all|+12.49 [11.52, 13.48]|−1.72 [−2.69, −0.75]|

For lists, replacing the question reduced Parts by 49.68 points in English and 27.85 in Chinese. Replacing the passage cost 52.56 and 39.69 points. The same reader achieved 52.73 and 39.71 points after JPEG degradation and 55.51 and 41.77 with typed inputs. All four decisions return source locations. Arbitrary selection from the text, given the references, has a much higher ceiling of 92.78 and 83.98 points even with the length constraint. This ceiling ignores rendering loss.

## Why lists remain incomplete

On 631 printable English lists, the mean estimated number of answers was 2.28 against 2.94 annotated. For 1,014 printable Chinese lists, the model predicted 4.17 against averages of 7.16 and 35.72 for the smallest and largest reference alternatives. Parts expected 70.45 and 51.60 points on the printable lists but scored 54.55 and 40.79. The difference includes an assumption of independent group memberships and possible differences in accepted phrasing. It cannot be attributed to a single factor.

## Replay

[Registration](protocol.md) · [algorithm](method.md) · [proof and scope](theory.md) · [recovery](recovery.md) · [accounting](accounting.md) · [reader](read.json) · [seal](seal.json) · [scores](result.json) · [independent check](check.json)

The recorded pass took 1,043.09 s with one CPU and an RTX 4090 D, including a 4.54 s restore, generating the four decisions and writing the audit records. The GPU board counter advanced by 93.46 kJ during the pass. It excludes host energy. The time covers the recorded pass alone. The recovery and accounting notes describe earlier attempts.

Of 23,170 requests in five views, 22,673 reached the network. The prior rate values varied on 9,203 retained tables, by at most 0.00000236 in absolute units. The verified decisions and witnesses reproduced. A separate computation over the new predictions differed by less than 3.55 × 10⁻¹³ in utility. The independent score check covers 92,680 decisions, 2,544 aggregates and 254 intervals. Independent computations of the same statistic do not constitute a new sample.
