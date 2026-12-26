# Can the reader anticipate the space it needs?

[Protocol](protocol.md) · [Proof](theory.md) · [Fit](fit.json) · [Replay](replay.json) · [All outputs](write.json) · [Checks before scoring](sealed.json) · [Results](result.json) · [Independent recount](recount.json)

On the original development comparison, forecasting a single printed line preserved the original typed TextVQA score of 83.40% and the rotated reader's printed score of 77.11%. It produced two correct answers on 99 of 256 passages, up from 23 for the original reader. Only seven of the nine requirements passed. The English to Chinese and Chinese to English translation differences had lower limits of −0.02234 and −0.02099, just short of the required −0.02. Neither length measure had an established advantage over the other. We keep Line as an experiment.

## What changed

The model makes **one choice before the first stroke**. It looks at a vector from the end of the question entering the last ten blocks. A scalar above 0.5 applies the fitted Plane rotations. Otherwise those blocks keep the original settings. The same choice applies throughout the answer. The learner sees no test answer, explicit task name, candidate length or external recommendation. It can infer regularities of a task from how the request looks.

We measured 32,768 training answers on the 1,120-pixel proof sheet. Of 25,764 requests presented as pictures, 14,997 had answers that fit on one line. A second target used the nearest attainable count based on token length. The cutoff of 16 yielded 15,074 positives. The labels differed on 3,983 requests. Both predictors used the same frozen vectors, 4,096 slopes and an intercept. The [implementation](../../../equisymbol/visual_dialogue/writing_span.py) computes the forecast on the current prompt with no first draft.

## Reading and writing

| Reader | Print % | Type % | English /128 | Chinese /128 | Book /64 | En→Zh | Zh→En |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 75.118 | 83.400 | 21 | 2 | 25 | 0.3837 | 0.5191 |
| Ink | 77.522 | 82.384 | 68 | 32 | 45 | 0.3849 | 0.4790 |
| Plane | 77.110 | 82.600 | 69 | 31 | 45 | 0.3819 | 0.4831 |
| Print* | 77.110 | 83.400 | 69 | 31 | 45 | 0.3819 | 0.4831 |
| Token* | 77.110 | 83.400 | 69 | 31 | 42 | 0.3868 | 0.4990 |
| Line | 77.110 | 83.400 | 68 | 31 | 41 | 0.3834 | 0.5097 |

Print and Type are TextVQA credit on 5,000 questions each. English, Chinese and Book require two correct answers to different questions on the same source. Translation uses the original WMT22 character score in each direction. The last two alternatives marked with an asterisk select entire saved replies, including the stop. Print selects Plane on every pictured question. Token uses the predicted length class in tokens.

## Matched differences

The first two columns use percentage points of answer credit. The next two use percentage points of complete pairs. The last two are differences in character score on its 0–1 scale. Brackets give the central 95% paired resampling interval.

| Line minus | Print | Type | Reading | Book | En→Zh | Zh→En |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +1.99 [+1.24, +2.76] | +0.00 [+0.00, +0.00] | +29.69 [+23.44, +35.94] | +25.00 [+14.06, +35.94] | -0.0003 [-0.0223, +0.0210] | -0.0094 [-0.0210, +0.0011] |
| Ink | -0.41 [-0.89, +0.07] | +1.02 [+0.43, +1.61] | -0.39 [-3.91, +3.12] | -6.25 [-14.06, +0.00] | -0.0016 [-0.0197, +0.0158] | +0.0307 [+0.0162, +0.0449] |
| Plane | +0.00 [+0.00, +0.00] | +0.80 [+0.22, +1.39] | -0.39 [-1.17, +0.00] | -6.25 [-12.50, -1.56] | +0.0014 [-0.0054, +0.0083] | +0.0266 [+0.0139, +0.0393] |
| Print | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -0.39 [-1.17, +0.00] | -6.25 [-12.50, -1.56] | +0.0014 [-0.0054, +0.0083] | +0.0266 [+0.0139, +0.0393] |
| Token | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -0.39 [-1.17, +0.00] | -1.56 [-4.69, +0.00] | -0.0034 [-0.0110, +0.0037] | +0.0107 [-0.0002, +0.0216] |

Intact passage minus exchanged passage for Line was +38.67 [+32.42, +44.53] percentage points.

## Which questions changed the reader?

Counts below use all requests, including exchanged pages. Near means within 0.01 of the threshold. Changes compare the two forecasts. Caps count unfinished Line outputs.

| Question | Calls | Line turns | Token turns | Changes | Near | Ties | Caps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| book/photograph | 128 | 103 | 107 | 4 | 1 | 0 | 1 |
| book/replacement | 128 | 112 | 112 | 6 | 1 | 0 | 0 |
| chart/photograph | 48 | 48 | 48 | 0 | 0 | 0 | 0 |
| chart/replacement | 48 | 48 | 48 | 0 | 0 | 0 | 0 |
| reading/photograph | 512 | 508 | 509 | 5 | 0 | 0 | 0 |
| reading/replacement | 512 | 511 | 511 | 2 | 0 | 0 | 2 |
| reading/typed | 512 | 0 | 0 | 0 | 0 | 0 | 5 |
| science/photograph | 48 | 48 | 48 | 0 | 0 | 0 | 0 |
| science/replacement | 48 | 48 | 48 | 0 | 0 | 0 | 0 |
| wmt22/photograph | 429 | 179 | 242 | 135 | 8 | 0 | 0 |
| wmt22/replacement | 429 | 175 | 241 | 134 | 10 | 0 | 0 |
| wmt22/typed | 429 | 0 | 0 | 0 | 0 | 0 | 0 |
| textvqa/photograph | 5000 | 5000 | 5000 | 0 | 0 | 0 | 3 |
| textvqa/typed | 5000 | 0 | 1 | 1 | 1 | 0 | 5 |
| Total | 13271 | 6780 | 6915 | 287 | 21 | 0 | 16 |

## When two questions require opposite settings

Static counts pairs where Original or Plane got both answers. Reachable allows the better setting separately for each question with hindsight. Opposed requires both settings in the same pair. Blocked counts opposed pairs that no threshold on these two forecasts could solve. Last column counts opposed pairs solved by the fixed cutoff.

| Group | Pairs | Static | Reachable | Opposed | Blocked | Solved opposed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Book | 64 | 46 | 46 | 0 | 0 | 0 |
| Reading | 256 | 105 | 110 | 5 | 3 | 0 |

## Other tasks and source collections

These are the component scores from the same fixed evaluation. Fractions use the original task metric. The Book rows count complete pairs. The chart and science sets have separate validation and test partitions. The control settings use the same answer selection as above.

| Source | Original | Ink | Plane | Print | Token | Line |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| book/affixes | 5 | 8 | 7 | 7 | 7 | 7 |
| book/books | 0 | 4 | 4 | 4 | 1 | 1 |
| book/hanziyuan | 1 | 1 | 1 | 1 | 1 | 1 |
| book/origin | 1 | 6 | 8 | 8 | 8 | 7 |
| book/parts | 3 | 8 | 8 | 8 | 8 | 8 |
| book/roots | 7 | 7 | 7 | 7 | 7 | 7 |
| book/shuowen | 1 | 4 | 3 | 3 | 3 | 3 |
| book/unihan | 7 | 7 | 7 | 7 | 7 | 7 |
| chart/test | 0.4167 | 0.7500 | 0.7500 | 0.7500 | 0.7500 | 0.7500 |
| chart/validation | 0.3333 | 0.6250 | 0.5833 | 0.5833 | 0.5833 | 0.5833 |
| reading/en | 21 | 68 | 69 | 69 | 69 | 68 |
| reading/en-news | 14 | 41 | 42 | 42 | 42 | 41 |
| reading/en-reviews | 7 | 27 | 27 | 27 | 27 | 27 |
| reading/zh | 2 | 32 | 31 | 31 | 31 | 31 |
| reading/zh-news | 1 | 17 | 15 | 15 | 15 | 15 |
| reading/zh-reviews | 1 | 15 | 16 | 16 | 16 | 16 |
| science/test | 0.9583 | 0.9167 | 0.9167 | 0.9167 | 0.9167 | 0.9167 |
| science/validation | 0.8750 | 0.8333 | 0.8333 | 0.8333 | 0.8333 | 0.8333 |
| wmt22/en-zh/conversation | 0.3908 | 0.3904 | 0.3903 | 0.3903 | 0.3899 | 0.3884 |
| wmt22/en-zh/ecommerce | 0.4123 | 0.4198 | 0.4006 | 0.4006 | 0.4139 | 0.4095 |
| wmt22/en-zh/news | 0.3875 | 0.3892 | 0.3759 | 0.3759 | 0.4025 | 0.3933 |
| wmt22/en-zh/social | 0.3420 | 0.3432 | 0.3529 | 0.3529 | 0.3460 | 0.3435 |
| wmt22/zh-en/conversation | 0.5008 | 0.4587 | 0.4599 | 0.4599 | 0.4699 | 0.4858 |
| wmt22/zh-en/ecommerce | 0.4967 | 0.4668 | 0.4683 | 0.4683 | 0.4946 | 0.4978 |
| wmt22/zh-en/news | 0.5859 | 0.5392 | 0.5506 | 0.5506 | 0.5832 | 0.5859 |
| wmt22/zh-en/social | 0.5600 | 0.5302 | 0.5451 | 0.5451 | 0.5611 | 0.5600 |


## What the switch explains

Of the 429 pictured translation requests, the two forecasts applied Plane on 179 and 242 respectively. Line raised Chinese to English character score by 0.0266 relative to always applying Plane (95% interval 0.0139 to 0.0393) but also lost four complete book pairs. It applied Plane on every printed TextVQA question and on 508 of the 512 pictured passage questions. Its strong reading result largely reflects that earlier training. **Five** passage pairs required opposite settings. Three had the wrong score order for any shared threshold. The frozen 0.5 cutoff solved none of the five. Varying the cutoff alone cannot repair a reply that both readers missed.

## Cost and checks

* [Plane](../reading-rotation/) fitted 81,920 parameters using the same 8,767,123,696-parameter Qwen3-VL-8B-Instruct network. Its training, the original corpus preparation and the saved activations are shared costs. Line adds [4,097 parameters](../../../models/glyph-stream/writing-span/), 16,460 stored bytes. Its one-core job for both controllers took 196 s including 34.4 s for the solve.
* The additional 13,271 outputs took 2,969 s, or 4.47 requests per second including startup, loading, writing and archiving on one RTX 4090 D. Peak PyTorch allocation was 17.53 GiB. The GPU counter covered 805.7 kJ on the whole board. These figures exclude the reused reader runs and CPU scoring. The [numerical replay](reduction.md) explains the initial batch difference.
* All 13,271 actual answer packets, raw marks and decisions matched the selected saved reader under the original batches. The recount reproduced these answers and 26,542 control selections. Sixteen Line outputs hit their cap. The [study](protocol.md) follows previous measurements on the same development data. Training used no development answers. No new confirmation is claimed.
