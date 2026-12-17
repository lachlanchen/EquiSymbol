# Reading short answers on 385 articles after screening for overlap

[Protocol](fresh.md) · [Enrollment](requests.json) · [Selection](selection.json) · [Reader](fresh-freeze.json) · [Larger comparator](generator.json) · [Results](fresh-result.json)

On 385 articles excluded from the earlier visual tests, Direct located both answers on **89 and 95** articles in the two typefaces, against 68 and 88 for Interaction. Direct spelled 330 and 345 of 770 answers. The 2.13-billion-parameter generator spelled 298 and 291.

Compared with Interaction, the change in locating both answers was 1.14 [−2.62, 4.24] and −0.15 [−3.33, 2.51] percentage points in sans and serif respectively. The intervals are paired 95% confidence intervals giving each collection the same weight.

Across four equally weighted collections the spelling advantage over Qwen3-VL-2B was 5.69 and 5.51 points, with positive lower limits in both prints. This average masks a weakness in Chinese news. In the serif setting Direct spelled 8 of 48 answers against 11 for Qwen and 10 for Interaction. On English news it spelled 227 of 384 against 176 and 206.

**Keep the current reader.** Neither interval for locating both answers excluded zero against Interaction. In Chinese news on serif pages, spelling fell 4.17 points against that reader. The three-point margin against the generator also failed. The 100-fold pass-time criterion held on the sans print alone. These outcomes leave open whether a compact language representation learned elsewhere can help the model choose which marks to return.

## What the reader returned

A site hit requires the annotated visible marks on the original page. A site pair requires both questions on one article to locate their respective marks. Text requires the entire spelling after whitespace removal. Text pairs require both spellings. The control erases the question for a reader and omits the page for Qwen. The generator must finish to earn text credit and cannot earn location credit. Individual counts are out of 770, pairs out of 385. The last column weights the four collections equally.

| Reader | Print | Sites | Site pairs | Text | Text pairs | Correct site and spelling | Control | Mean text (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Interaction | Sans | 310 | 68 | 287 | 59 | 287 | 66 | 27.52 |
| Interaction | Serif | 333 | 88 | 330 | 87 | 330 | 73 | 29.27 |
| Direct | Sans | 360 | 89 | 330 | 82 | 330 | 61 | 31.19 |
| Direct | Serif | 349 | 95 | 345 | 93 | 345 | 39 | 31.42 |
| Qwen3-VL-2B | Sans | – | – | 298 | 75 | – | 12 | 25.50 |
| Qwen3-VL-2B | Serif | – | – | 291 | 67 | – | 12 | 25.91 |

## Where the answers came from

Two original questions about each page had disjoint accepted spans. Each page was typeset twice at 28 pixels. English changed from Liberation Sans to DejaVu Serif, Chinese from Noto Sans CJK SC to Noto Serif CJK SC. Lines reflowed. A reader saw an entire grayscale PNG with a typed question. Both questions about each page share the same image. To prevent the largest collection dominating the comparison, we average the four collection rates rather than the 770 binary outcomes.

The first number of each pair gives correct spellings on the sans print and the second on serif. The right columns give percentage point differences with paired 95% intervals. Each of the smaller collections contains only 20 or 24 article families.

| Source | Requests | Interaction | Direct | Qwen | Direct minus Qwen, sans | Serif |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| en-news | 384 | 182, 206 | 213, 227 | 188, 176 | 6.51 [0.26, 12.76] | 13.28 [7.29, 19.27] |
| en-reviews | 298 | 90, 112 | 101, 104 | 101, 104 | 0.00 [−6.38, 6.71] | 0.00 [−6.71, 6.71] |
| zh-news | 48 | 12, 10 | 11, 8 | 8, 11 | 6.25 [−6.25, 18.75] | −6.25 [−18.75, 6.25] |
| zh-reviews | 40 | 3, 2 | 5, 6 | 1, 0 | 10.00 [2.50, 20.00] | 15.00 [5.00, 25.00] |

## Paired differences

Each resample retains the two questions and all readers, controls and prints of one article together. We used 10,000 independent draws within each collection and averaged the four estimates at each draw. Brackets show percentile intervals in points. The control on a generator measures whether seeing the page helped. The control on a reader measures whether seeing the question helped.

| Difference (points) | Sans | Serif |
| --- | ---: | ---: |
| Direct − Interaction, both sites | 1.14 [−2.62, 4.24] | −0.15 [−3.33, 2.51] |
| Direct − erased, site | 26.46 [22.21, 30.70] | 28.12 [23.70, 32.60] |
| Qwen − question only, text | 24.21 [20.90, 27.93] | 24.62 [21.34, 28.19] |
| Direct − Qwen, text | 5.69 [1.04, 10.26] | 5.51 [0.97, 10.00] |

## Time from the compressed file to a reply

One RTX 4090 D. For each print and implementation, the first 16 articles in each collection supplied 128 requests. Each timed pass starts from the original file bytes for every request. The three warm passes include decompression, locating and reading the print, answer selection and spelling, or the full generation for Qwen3-VL-2B-Instruct. Pass and request times are medians. The last column divides total time over all calls by the number of correct spellings among those calls.

| Reader | Print | Pass (s) | Request (ms) | 95th (ms) | Correct | Unchanged | Calls | ms per correct |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Interaction | Sans | 0.414 | 3.28 | 3.94 | 108 | 384 | 384 | 11.52 |
| Interaction | Serif | 0.433 | 3.41 | 4.24 | 114 | 384 | 384 | 11.32 |
| Direct | Sans | 0.388 | 3.15 | 3.98 | 135 | 384 | 384 | 9.00 |
| Direct | Serif | 0.420 | 3.33 | 4.49 | 141 | 384 | 384 | 9.17 |
| Qwen3-VL-2B | Sans | 41.339 | 185.23 | 995.22 | 114 | 384 | 384 | 1102.84 |
| Qwen3-VL-2B | Serif | 41.100 | 173.38 | 1073.20 | 111 | 384 | 384 | 1143.35 |

Relative to Direct, Qwen took 106.67 and 97.95 times as long on the two median passes and 58.73 and 52.13 times as long on median individual requests. The ratio of learned parameter counts was 104.40 (2,127,532,032 and 20,378,074). The complete reader count includes the camera and writing components. Fonts, fixed image tables and working memory are separate costs. The weakest lower limits on spelling relative to Qwen were −6.38 and −18.75 percentage points.

Sources are [SQuADShifts](https://proceedings.mlr.press/v119/miller20a.html) and [M2QA](https://github.com/UKPLab/m2qa). We checked for matches against earlier articles, questions, 47-character normalized runs and a measured pretraining stream of 9,258,002 records. Paraphrases or familiarity to externally trained models can remain. These results concern answer selection from rendered articles. They do not evaluate open conversation, translation or natural photographs. Individual predictions, questions and pages remain private.

Direct restored in 3.45 s and Interaction in 6.50 s in the same process. The generator restored in 1.39 s in its own process. These times exclude earlier runtime setup. Peak device allocations were 316.3 MB for the two-reader run and 4,424.4 MB for the generator. Each reader used 37.7 MB of additional tables. Host memory peaks were 5.15 GB and 11.66 GB, respectively. Board counters span different workloads, including the controls, so we do not convert the run totals to a matched energy claim. Of the 770 generator responses in each print, 15 and 16 respectively reached the limit. All 768 generator repeats were identical.

The first [scoring attempt](scoring.md) stopped before grading the first article. The completed comparison used the previously tested per-question index, retaining every enrolled page and both original releases.

## How much did the article mix affect the clock?

We [recalculated](../../../research/paired_page_cost.py) the measurements from all individual durations in nanoseconds. Each ratio divides the generator's time by the reader's. For cost per correct spelling each time is the sum of all durations divided by that model's total correct answers on the same requests, including repetitions. A slow incorrect answer counts in full.

| Print | Median pass | Median request | Time per correct spelling |
| --- | ---: | ---: | ---: |
| Sans | 106.67 [90.92, 123.03] | 58.73 [47.19, 80.28] | 122.50 [87.06, 173.50] |
| Serif | 97.95 [84.83, 111.90] | 52.13 [43.09, 63.70] | 124.74 [89.88, 176.54] |

The [intervals](timed-articles.json) give percentiles 2.5 and 97.5 over 10,000 resamples. We resampled 16 whole articles within each collection, retaining both questions, both printings and all three calls in order for each model. These limits describe variation with article mix in the timed sample. They do not measure uncertainty between training runs or between devices. We added the resampling after seeing the first comparison. The decisions use the original measures.
