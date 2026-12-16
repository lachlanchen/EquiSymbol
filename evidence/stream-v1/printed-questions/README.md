# A small reader and a generator on the same 512 printed questions

Pages selected the exact answer region **140 times in 512 questions**. Qwen3-VL-2B-Instruct returned a stopped answer with the right wording 136 times. The four-answer difference conceals a reversal across languages. On English, Pages scored 123/256 against 100. On Chinese, Pages scored 17/256 against 36. The overall difference was 0.78 percentage points with a paired 95% interval of −3.32 to +4.88 points. This comparison establishes neither equivalence nor superiority.

The [planned candidate](protocol.md) was Aligned, a compact reader that predicts language features from visible glyphs during training. Aligned scored **52/512**. It missed the required quality margin in all four collections. The other readers, including Pages, were specified as descriptive controls. No camera or reader was changed after viewing the generator's replies.

## What the scores count

Two questions were asked about each of 256 articles, with 64 articles in each [reserved group](../answer-prediction/transfer/protocol.md). The English articles came from [SQuADShifts](https://proceedings.mlr.press/v119/miller20a.html) and the Chinese articles from [M2QA](https://github.com/UKPLab/m2qa). The reader received the original page PNG and the question as glyphs. It had to select all and only the visible marks of one accepted answer region. The generator received the same PNG and the question as text. Its reply had to terminate and match one accepted answer after removing whitespace. Identical strings elsewhere on the page can earn credit on this latter rule.

| Exact answers per 128 | English news | English reviews | Chinese news | Chinese reviews | Total | Both on one page, of 256 |
|---|---:|---:|---:|---:|---:|---:|
| Aligned | 27 | 18 | 6 | 1 | 52 | 6 |
| Predict | 45 | 27 | 11 | 5 | 88 | 12 |
| Pages | 72 | 51 | 12 | 5 | 140 | 31 |
| Qwen with page image | 61 | 39 | 27 | 9 | 136 | 25 |
| Same replies, unique occurrence required | 54 | 37 | 19 | 6 | 116 | 21 |
| Qwen with passage text | 24 | 23 | 14 | 6 | 67 | 5 |
| Qwen with question alone | 2 | 0 | 2 | 0 | 4 | 0 |

Of 512 image responses, 477 stopped, 118 matched including whitespace, and 160 had no matching visible string anywhere on the page. Twenty credited answers occurred more than once. Requiring a unique occurrence still left Aligned 12.50 points behind (95% interval 8.20 to 16.80 points). The difference between the original image score and question alone was 25.78 points (22.26 to 29.49). Against passage text it was 13.48 points (9.96 to 16.99). These are results for a particular copy instruction, processor, greedy decoder and 96-piece limit. A different text format could change that comparison. Previous exposure of the external model to public source material is unknown.

| Reader minus image generator, percentage points | Aligned | Pages |
|---|---:|---:|
| English news | −26.56 [−36.72, −16.41] | +8.59 [−0.78, +17.97] |
| English reviews | −16.41 [−25.78, −7.03] | +9.38 [−0.78, +18.75] |
| Chinese news | −16.41 [−25.00, −7.81] | −11.72 [−20.31, −3.91] |
| Chinese reviews | −6.25 [−10.94, −1.56] | −3.13 [−8.59, +2.34] |

Intervals use 10,000 passage resamples within collection, keeping both questions together. The quality criterion required the lower limit for Aligned to reach −3 points in every collection. On Chinese reviews no system answered both questions correctly on the same page.

## Cost from the input page to the reply

The same RTX 4090 D and one host core served three passes through 64 requests in each condition. Each call started with the uncut encoded page and its question. No earlier page state was supplied. Startup was measured separately. All repeated outputs agreed with the originals. Seconds per hit divide the total time by three times the number correct in one pass. The 64-request subset need not represent the full study.

| Model | Learned parameters | Load, s | 192 calls, s | Median / p95, ms | Right per 64 | Seconds per hit |
|---|---:|---:|---:|---:|---:|---:|
| Aligned | 401,421 | 0.013 | 6.783 | 32.6 / 59.2 | 6 | 0.377 |
| Pages | 40,813,398 | 1.177 | 9.075 | 44.8 / 70.5 | 15 | 0.202 |
| Qwen image | 2,127,532,032 | 5.994 | 60.404 | 151.9 / 1,075.1 | 16 | 1.258 |

The reader process reached 1,217,111,552 GPU bytes with controls and the generator reached 4,406,556,160 bytes. Peak allocation reflects what each process loaded. Qwen had 5,300 times as many learned parameters as Aligned and 52.13 times as many as Pages. Aligned was 8.91 times faster overall and 3.34 times faster per hit. Pages was 6.66 times faster overall than Qwen. Its lower time per hit makes the larger reader a useful starting point for further work on real pages. Neither measured a hundredfold speed gain at retained quality. Quoting a region is a narrower task than generating an unrestricted answer.

## Traceability

[Original Qwen model](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) · [technical report](https://arxiv.org/abs/2511.21631) · [request preparation](requests.json) · [generation and timing](freeze.json) · [paired scores](result.json) · [reader timing](../pooled-reader/transfer/cost.json) · [independent recount](recount.json)

The [recount](../../../research/printed_questions/verify.py) reconstructs all 1,536 replies' string grades, 3,584 physical selections and 94 intervals from archived records. It checks three timing ledgers without loading either model. The original questions, images, answers and item-level grades remain private. The external model supplied offline training targets for Aligned and served separately as the comparator. It took no part in either reader's inference.
