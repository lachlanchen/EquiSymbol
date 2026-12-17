# When the page lacks an answer

[Protocol](protocol.md) · [Method](method.md) · [Course](course.json) · [Fit](fit.json) · [Responses](freeze.json) · [Results](result.json)

The six-layer reader found 2,723 correct regions on 4,058 answerable English questions on clean prints. It also supplied a quotation on every one of 4,180 English questions with no answer. The extra contextual decision head learned to withhold some Chinese answers, yet it released **every English proposal**. Its paired utility fell below the ordinary confidence rule in both languages and prints. The decision remains to show proposals as selections from the page, with their evidence. A selection alone does not establish that the question has an answer.

## Scoring two decisions

The [earlier comparison](../visual-evidence/) trained the reader and the absence decision together. Here the [Bound reader](../visual-phrases/) stays frozen. Always releases its preferred interval. Confidence uses the probability of that interval. Scalar uses six properties of the visual interval distribution and the request. Context adds the hidden representations of the question, the winning region and alternatives. Each method with a threshold uses the same filtered calibration cases and the same retention constraint.

The material comprises 8,238 SQuAD 2.0 questions on 866 paragraphs from 35 families, and 1,047 DuReader Checklist questions on 1,040 passages from 1,038 families. All are development data used in a prior comparison. The earlier overlap screen left no English question free of every measured overlap. These are paired comparisons, with limited evidence about transfer. Each column below counts the same requests in two print conditions. The location and spelling denominators are 4,058 in English and 460 in Chinese. Correct refusal denominators are 4,180 and 587. Balanced is the average of the correct location rate on answerable requests and the refusal rate on absent requests, as a percentage. Pairs require both decisions correct on the same paragraph, among 3,644 English pairs and only three Chinese pairs. Retained counts correct locations on a different set of 512 answerable questions per language.

| Language | Print | Decision | Locations | Spellings | Refusals | Balanced (%) | Pairs | Retained |
|---|---|---|---:|---:|---:|---:|---:|---:|
| en | clean | always | 2723 | 2434 | 0 | 33.55 | 0 | 307 |
| en | clean | confidence | 2520 | 2249 | 998 | 42.99 | 393 | 278 |
| en | clean | context | 2723 | 2434 | 0 | 33.55 | 0 | 307 |
| en | clean | scalar | 2721 | 2432 | 12 | 33.67 | 7 | 306 |
| en | jpeg | always | 2804 | 2550 | 0 | 34.55 | 0 | 308 |
| en | jpeg | confidence | 2577 | 2344 | 994 | 43.64 | 386 | 281 |
| en | jpeg | context | 2804 | 2550 | 0 | 34.55 | 0 | 308 |
| en | jpeg | scalar | 2802 | 2548 | 13 | 34.68 | 7 | 306 |
| zh | clean | always | 101 | 97 | 0 | 10.98 | 0 | 177 |
| zh | clean | confidence | 94 | 90 | 248 | 31.34 | 0 | 147 |
| zh | clean | context | 100 | 96 | 148 | 23.48 | 0 | 158 |
| zh | clean | scalar | 91 | 88 | 330 | 38.00 | 1 | 138 |
| zh | jpeg | always | 101 | 98 | 0 | 10.98 | 0 | 178 |
| zh | jpeg | confidence | 95 | 92 | 244 | 31.11 | 0 | 149 |
| zh | jpeg | context | 100 | 97 | 144 | 23.14 | 0 | 159 |
| zh | jpeg | scalar | 90 | 87 | 324 | 37.38 | 1 | 140 |

The following differences subtract the indicated control from Context. Intervals are 95% paired family bootstrap intervals in percentage points, with 10,000 draws. The Chinese pair estimates are descriptive and use only draws containing a pair. The machine record includes the number of omitted draws. On both Chinese retention panels the fraction kept missed the 90% minimum.

| Language | Print | Subtract | Balanced | Both decisions |
|---|---|---|---:|---:|
| en | clean | confidence | -9.44 [-10.81, -8.01] | -10.78 [-12.88, -8.97] |
| en | clean | scalar | -0.12 [-0.21, -0.05] | -0.19 [-0.33, -0.08] |
| en | clean | always | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| en | jpeg | confidence | -9.09 [-10.48, -7.69] | -10.59 [-12.61, -8.83] |
| en | jpeg | scalar | -0.13 [-0.23, -0.04] | -0.19 [-0.33, -0.08] |
| en | jpeg | always | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| zh | clean | confidence | -7.87 [-10.31, -5.42] | 0.00 [0.00, 0.00] |
| zh | clean | scalar | -14.52 [-17.01, -11.99] | -33.33 [-100.00, 0.00] |
| zh | clean | always | 12.50 [10.73, 14.30] | 0.00 [0.00, 0.00] |
| zh | jpeg | confidence | -7.97 [-10.50, -5.49] | 0.00 [0.00, 0.00] |
| zh | jpeg | scalar | -14.25 [-16.75, -11.72] | -33.33 [-100.00, 0.00] |
| zh | jpeg | always | 12.16 [10.39, 13.93] | 0.00 [0.00, 0.00] |

On the 1,032 Chinese development questions without measured overlap, the same pattern held.

| Language | Print | Decision | Locations | Answerable | Refusals | Absent | Balanced (%) |
|---|---|---|---:|---:|---:|---:|---:|
| zh | clean | always | 99 | 448 | 0 | 584 | 11.05 |
| zh | clean | confidence | 92 | 448 | 247 | 584 | 31.42 |
| zh | clean | context | 98 | 448 | 147 | 584 | 23.52 |
| zh | clean | scalar | 89 | 448 | 328 | 584 | 38.02 |
| zh | jpeg | always | 99 | 448 | 0 | 584 | 11.05 |
| zh | jpeg | confidence | 93 | 448 | 242 | 584 | 31.10 |
| zh | jpeg | context | 98 | 448 | 143 | 584 | 23.18 |
| zh | jpeg | scalar | 88 | 448 | 322 | 584 | 37.39 |

## Why the common threshold can fail

During fitting, 36,727 of 53,213 English answerable questions were already represented in the earlier reading course. Only 17 of 27,465 unanswerable questions were. This imbalance provides a possible cue to class and complicates calibration. All 658 calibration requests passed the overlap filter. The retention constraint on that split used just 74 correct English and 32 correct Chinese proposals. The learned common cutoff for Context was −9.380 log odds, retaining 74 and 31 of them. These observations do not identify what drove the score on any particular question.

A useful test would control prior exposure while requiring each representation to separate two questions about the very same page. It would also need to preserve good answers on the original answerable material. Neither tuning the cutoff on these results nor looking only at declines would test that hypothesis.

## Execution

The context model adds 304,643 parameters and 12 fitted statistics, bringing the total to 20,823,787 entries. Each fitted head ran six passes of 100,438 examples with 393 updates per pass. The joint collection of features and training took 20.09 seconds on one RTX 4090 D, with 3,581,602,816 bytes peak allocated device memory. The completed collection of 20,618 responses and repeated timings took 179.18 seconds. The original and proposed images occupied 24,416 distinct image records. Every call completed. Labels were joined after the answers were frozen.

The [first timing assertion](repeat.md) stopped a prior 190.51-second collection before any responses were retained. In the replacement measurement, 506 of 512 repetitions agreed in all numerical fields. On six of the 256 repeated Context calls a score changed, by at most 0.000000239. All 512 repeated visible answers and decisions agreed. For the last three passes over the same 64 prompts, the median single-call time rose from 6.00 to 6.61 ms. Median pass time rose from 379 to 422 ms. This ordinary execution includes the camera and spelling.
