# How much of the supporting sentence should a reader show?

A short reply can be hard to check. When a reader answers *no*, highlighting the answer itself often shows nothing. On 1,619 CoQA questions whose main reference said *yes* or *no*, highlighting only the proposed quotation gave a mean location cosine of 0.007. A second selection from the same trained network raised it to 0.574.

[Design](protocol.md) · [Reason for the square root](theory.md) · [Scores](result.json) · [Check](check.json) · [Reader](release.json)

## One setting changed in training

All three readers take the previous question and current question with the page. None of them sees the previous answer. They have 32,066,037 parameters apiece. Each started at the same visual reader and trained for 26,957 updates. The [Words reader](../turn-memory/) rewards attention anywhere inside the human evidence. Flat spreads one unit evenly over all its marks. Root scales this last term by the square root of the number of marks divided by eight. At inference each picks an interval of up to 256 marks, maximizing the attention mass divided by the square root of the interval length.

We used all 7,983 English questions on the 500 printed development stories of [CoQA](https://stanfordnlp.github.io/coqa/), a collection used in earlier work. Training used the official training stories. Each score includes misses. F1 uses the official reference averaging. The location cosine is the number of marks in common divided by the geometric mean of the two lengths, computed on the 7,918 available human annotations. The product averages answer F1 times cosine **within** each turn. IoU divides the number of shared marks by the number in either interval.

| Location target | Answer F1 | Cosine | Product | IoU ≥ ½ | Mean highlight length |
|---|---:|---:|---:|---:|---:|
| Words | 74.95 | 34.29 | 30.00 | 1,072 | 9.5 |
| Flat | 74.96 | 54.94 | 46.82 | 3,231 | 43.1 |
| Root | 74.72 | 57.93 | 49.26 | 3,620 | 59.3 |

The first three numerical columns show points out of 100. The mean annotation length was 52.0. Root gained 19.26 points on the product against Words (95% interval 17.88 to 20.65) and 2.43 against Flat (1.69 to 3.17). Its answer F1 changed by −0.23 against Words (−0.60 to 0.15). Intervals use 10,000 paired draws of stories within domain. They describe repeated development comparisons without adjustment for multiplicity. Both changes in training met the [selection rule](protocol.md). Root was the first preference under that rule.

## What a highlight means

For Root, rotating the highlights to the next question on the same page reduced location cosine to 13.63 points. Returning only the quotation under the answer gave 34.96. Substituting a different story reduced answer F1 to 15.26. The product on typed pages reached 49.79. These controls support a dependence on the question and its page. They do not show that a highlight is sufficient to justify the answer. More than half of the proposed highlights missed the half-IoU criterion.

## Cost and checks

The [Root fit](root.json) took 799.7 seconds with 4.88 GiB peak allocated on a 4090 D. The [printed pass](read-root.json) took 72.45 seconds with weights loaded. Separately, [choosing 7,907 regions](seal.json) took 8.51 seconds and writing their ink took 30.00 seconds on CPU. The reader proposed 6,032 quotations and 1,875 short answers, with 76 failed turns. Four replies were blank. Each failure or blank received zero answer credit. The [independent check](check.json) recovered 71,847 outcomes across the three fits and three input conditions and all 69 intervals. It verified 47,898 original-input records across print and text. The weights, source pages, answers and reading histories remain on the workstation.
