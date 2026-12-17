# Where does the answer start and end?

[Ask the reader](reading-room.md) · [Registration](protocol.md) · [Model](release.json) · [Address preservation](positions.md) · [Answers](freeze.json) · [Analysis](result.json) · [Original inputs](../context-words/fresh.md) · [Camera speed](focused-result.md) · [Training](training.md) · [Code](../../../equisymbol/phrases.py)

With the original mapping between runs of marks and word representations, Bound located both answers on **152 and 149** articles in the two typefaces, against 98 and 97 for Permuted. Bound spelled 426 and 450 of 770 answers. The 2.13-billion-parameter generator spelled 298 and 291.

Compared with Permuted, the change in locating both answers was 10.46 [5.29, 15.67] and 9.21 [4.31, 14.02] percentage points in sans and serif respectively. The intervals are paired 95% confidence intervals giving each collection the same weight.

**Use Bound for reading printed paragraphs.** It passed both comparisons with Interaction and with erased questions. It gained at least 7.5 points in both location and spelling in every collection and print relative to Interaction. Our separate [Direct reader](../context-words/confirmation.md) had spelled 330 and 345 answers here. The estimated gain from correctly assigning a pretrained representation comes from the controlled comparison with Permuted. Several other design choices changed between Direct and Bound.

## From signs to words and back

The camera makes cuts and estimates the identity of each sign. A learned visual dictionary links runs of shapes to pretrained word fragments. An unrecognized mark can occupy its own position. Full attention runs on the shorter sequence. A local conditional distribution [divides an endpoint's mass](theory.md) among the individual marks. It can point inside a word. The answer consists of original cuts and the working interpretation. If the images permit a unique reading, the reader can also supply a digital spelling.

Both models had the same 20,519,132 learned entries, including 3,145,728 one-byte assignments. [They used the same training course](training.md), started with the same contextual blocks and saw no answer options. The assignments were shuffled only in Permuted. Each reader made 3,080 decisions, with and without the question content. On intact inputs the two models grouped the same 945,934 marks into 272,170 attention positions. The total includes both prints and repeated appearances of the same article. No input was dropped.

## Which advantage is established?

Bound exceeded Qwen3-VL-2B-Instruct on mean spelling by 16.57 and 15.53 percentage points. Each collection had a higher observed score in both prints. The preregistered requirement for a matched comparison allows at most a three-point disadvantage at the lower confidence limit **in every collection**. For serif Chinese news that limit was −6.25 points. Chinese reviews were difficult even though Bound improved over the other systems. Only six and five of forty questions received a correct spelling.

Qwen has 103.69 times as many learned parameters. It also generates answers beyond the page. The current task rewards selecting and spelling a passage. We did not establish a general 100-fold reduction in cost at matched quality. The question-only generator and erased-question reader both lost substantial accuracy. The pretrained text encoders and Qwen may have encountered source articles elsewhere.

## What the reader returned

A site hit requires the annotated visible marks on the original page. A site pair requires both questions on one article to locate their respective marks. Text requires the entire spelling after whitespace removal. Text pairs require both spellings. The control erases the question for a reader and omits the page for Qwen. The generator must finish to earn text credit and cannot earn location credit. Individual counts are out of 770, pairs out of 385. The last column weights the four collections equally.

| Reader | Print | Sites | Site pairs | Text | Text pairs | Correct site and spelling | Control | Mean text (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Interaction | Sans | 310 | 68 | 287 | 59 | 287 | 66 | 27.52 |
| Interaction | Serif | 333 | 88 | 330 | 87 | 330 | 73 | 29.27 |
| Permuted | Sans | 348 | 98 | 317 | 83 | 317 | 60 | 27.42 |
| Permuted | Serif | 356 | 97 | 352 | 96 | 352 | 64 | 30.00 |
| Bound | Sans | 457 | 152 | 426 | 132 | 426 | 53 | 42.08 |
| Bound | Serif | 456 | 149 | 450 | 146 | 450 | 66 | 41.45 |
| Qwen3-VL-2B | Sans | – | – | 298 | 75 | – | 12 | 25.50 |
| Qwen3-VL-2B | Serif | – | – | 291 | 67 | – | 12 | 25.91 |

## Where the answers came from

Two original questions about each page had disjoint accepted spans. Each page was typeset twice at 28 pixels. English changed from Liberation Sans to DejaVu Serif, Chinese from Noto Sans CJK SC to Noto Serif CJK SC. Lines reflowed. A reader saw an entire grayscale PNG with a typed question. Both questions about each page share the same image. To prevent the largest collection dominating the comparison, we average the four collection rates rather than the 770 binary outcomes.

The first number of each pair gives correct spellings on the sans print and the second on serif. The right columns give percentage point differences with paired 95% intervals. Each of the smaller collections contains only 20 or 24 article families.

| Source | Requests | Interaction | Permuted | Bound | Qwen | Bound minus Qwen, sans | Serif |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| en-news | 384 | 182, 206 | 205, 224 | 254, 273 | 188, 176 | 17.19 [10.94, 23.44] | 25.26 [19.27, 30.99] |
| en-reviews | 298 | 90, 112 | 102, 118 | 148, 158 | 101, 104 | 15.77 [9.06, 22.82] | 18.12 [11.41, 24.83] |
| zh-news | 48 | 12, 10 | 7, 7 | 18, 14 | 8, 11 | 20.83 [6.25, 35.42] | 6.25 [−6.25, 18.75] |
| zh-reviews | 40 | 3, 2 | 3, 3 | 6, 5 | 1, 0 | 12.50 [5.00, 22.50] | 12.50 [5.00, 22.50] |

## Paired differences

Each resample retains the two questions and all readers, controls and prints of one article together. We used 10,000 independent draws within each collection and averaged the four estimates at each draw. Brackets show percentile intervals in points. The control on a generator measures whether seeing the page helped. The control on a reader measures whether seeing the question helped.

| Difference (points) | Sans | Serif |
| --- | ---: | ---: |
| Bound − Permuted, both sites | 10.46 [5.29, 15.67] | 9.21 [4.31, 14.02] |
| Bound − Interaction, both sites | 13.13 [8.01, 18.50] | 9.68 [4.51, 14.93] |
| Bound − erased, site | 38.68 [33.83, 43.79] | 37.00 [32.49, 41.77] |
| Qwen − question only, text | 24.21 [20.93, 27.83] | 24.62 [21.27, 28.16] |
| Bound − Qwen, text | 16.57 [11.58, 21.75] | 15.53 [11.14, 20.10] |

## Time from the compressed file to a reply

One RTX 4090 D. For each print and implementation, the first 16 articles in each collection supplied 128 requests. Each timed pass starts from the original file bytes for every request. The three warm passes include decompression, locating and reading the print, answer selection and spelling, or the full generation for Qwen3-VL-2B-Instruct. Pass and request times are medians. The last column divides total time over all calls by the number of correct spellings among those calls.

| Reader | Print | Pass (s) | Request (ms) | 95th (ms) | Correct | Unchanged | Calls | ms per correct |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Interaction | Sans | 0.414 | 3.28 | 3.94 | 108 | 384 | 384 | 11.52 |
| Interaction | Serif | 0.433 | 3.41 | 4.24 | 114 | 384 | 384 | 11.32 |
| Permuted | Sans | 0.471 | 3.58 | 5.59 | 114 | 384 | 384 | 12.52 |
| Permuted | Serif | 0.479 | 3.70 | 5.86 | 105 | 384 | 384 | 14.21 |
| Bound | Sans | 0.537 | 4.02 | 6.09 | 183 | 384 | 384 | 9.09 |
| Bound | Serif | 0.481 | 3.82 | 5.12 | 174 | 384 | 384 | 8.48 |
| Qwen3-VL-2B | Sans | 41.339 | 185.23 | 995.22 | 114 | 384 | 384 | 1102.84 |
| Qwen3-VL-2B | Serif | 41.100 | 173.38 | 1073.20 | 111 | 384 | 384 | 1143.35 |

Relative to Bound, Qwen took 76.98 and 85.36 times as long on the two median passes and 46.08 and 45.36 times as long on median individual requests. The ratio of learned parameter counts was 103.69 (2,127,532,032 and 20,519,132). The complete reader count includes the camera and writing components, as well as the discrete word assignments. Fonts, fixed image tables and working memory are separate costs. The weakest lower limits on spelling relative to Qwen were 5.00 and −6.25 percentage points.

Interaction and Qwen are the same original outputs and measurements as in the [independent article comparison](../context-words/confirmation.md). These are separate models on the same requests. These results concern answer selection from rendered articles. They do not evaluate open conversation, translation or natural photographs. Individual predictions, questions and pages remain private.

## How much did the article mix affect the clock?

We [recalculated](../../../research/paired_page_cost.py) the measurements from all individual durations in nanoseconds. Each ratio divides the generator's time by the reader's. For cost per correct spelling each time is the sum of all durations divided by that model's total correct answers on the same requests, including repetitions. A slow incorrect answer counts in full.

| Print | Median pass | Median request | Time per correct spelling |
| --- | ---: | ---: | ---: |
| Sans | 76.98 [65.73, 88.91] | 46.08 [37.29, 62.92] | 121.31 [87.08, 172.21] |
| Serif | 85.36 [73.70, 97.06] | 45.36 [37.69, 55.24] | 134.79 [99.61, 187.15] |

The [intervals](timed-articles.json) give percentiles 2.5 and 97.5 over 10,000 resamples. We resampled 16 whole articles within each collection, retaining both questions, both printings and all three calls in order for each model. These limits describe variation with article mix in the timed sample. They do not measure uncertainty between training runs or between devices. We added the resampling after seeing the first comparison. The decisions use the original measures.

These intervals cover the 64 timed articles. The ratios for time per correct answer are larger than those for median requests partly because a few generator answers took much longer. They are properties of this workload. The speed criterion uses the unadjusted clocks.
