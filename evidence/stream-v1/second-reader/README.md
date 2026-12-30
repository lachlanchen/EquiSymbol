# When should a visual reader ask for help?

On 768 [pictured questions](../screen-energy/), handing the 225 least decisive readings to an 8B model replaced 36 errors with exact answers and lost 66 answers that were already exact. Word F1 rose by 0.68 points, with a paired 95% interval from −1.93 to 3.34. The rule did better than indiscriminate referral. It missed the requirement for an improvement over the small reader alone. We kept the two methods separate.

[Rule and controls](protocol.md) · [Decision theory](decision.md) · [Outcome](result.json) · [Implementation](../../../research/second_reader/)

## What each reader contributed

The native reader kept an answer if it completed, had a nonempty reading and gave its selected action more probability than all alternatives combined. All other calls went to a second reader on the same two pictures. A selected action identifies a location or a learned reply. A low probability on one location can mean several places say the same thing.

| Method | Exact | Complete and nonempty | Word F1 | Estimated resident seconds |
|---|---:|---:|---:|---:|
| Lines | 543 | 760 | 81.71 | 37.85 |
| Lines then 8B if needed | 513 | 766 | 82.39 | 156.67 |
| 8B | 267 | 763 | 65.42 | 368.93 |
| Lines then 2B if needed | 478 | 759 | 73.36 | 110.87 |
| 2B | 134 | 728 | 37.76 | 258.76 |

The native answer was already exact on 92 of the 225 requests sent for review. The 8B reader got 62 exact there and the 2B reader got 27. Among the 543 retained requests the native response was exact on 451. The table uses the fitted readers' measured returns. For two-stage rules we add both elapsed times on reviewed requests. No extra model generation, shared execution or model-switch overhead was measured. The two-stage times are estimates.

## Would any second reading help?

In each collection and layout, one lottery sends any request to the companion with the same probability, matching the expected number sent by the rule. A second lottery matches the expected additional time. The table gives changes in F1 points for selective referral compared with each alternative. We resampled articles and comments 10,000 times within collections, recalculating lottery probabilities on each draw.

| Comparator | 8B as second reader | 2B as second reader |
|---|---:|---:|
| Native reader alone | +0.68 (−1.93 to 3.34) | −8.35 (−11.27 to −5.53) |
| Companion alone | +16.97 (13.40 to 20.63) | +35.60 (31.06 to 40.28) |
| Equal expected calls | +5.18 (3.02 to 7.30) | +4.66 (2.51 to 6.82) |
| Equal expected time | +5.68 (3.57 to 7.73) | +4.88 (2.58 to 7.13) |

Choosing in hindsight by the actual improvement on each request, with the same number sent per collection and layout, would yield 91.42 F1 with 8B and 86.75 with 2B. These are upper bounds that use the correct answers. They illustrate the gap between an uncertain first reading and a useful correction. The [proof](decision.md) bounds how much is lost when estimated improvements per unit cost have bounded error. We have no such error guarantee for the readers.

We fixed the secondary analysis before opening the quality comparison and after an interrupted native acquisition. A [repeat](../screen-energy/attempt.md) matched all 964 returned answers, including warm-up calls, and all 4,391 distinct stored media entries. Some internal traces changed. The analysis shares paragraphs, images and model calls with the parent study. It gives no independent confirmation on new material.
