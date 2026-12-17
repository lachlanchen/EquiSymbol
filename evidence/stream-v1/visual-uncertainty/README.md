# Keeping more readings of a letter did not improve answer selection

[Plan](protocol.md) · [Frozen answers](freeze.json) · [Numerical results](result.json) · [Model](../../../equisymbol/uncertain_page.py) · [Repeated shapes](../../../equisymbol/visual_runs.py)

A page can have clear boundaries and still admit several readings of a mark. One way to handle that ambiguity is to wait until the question arrives before reducing each image to a single spelling. For instance, if the first of two similar shapes is barely more probable than the second, a run that starts with the second shape may still be a plausible match to the question. Here the reader keeps a distribution for each mark and integrates it twice, first for what the mark looks like and then for matches between runs in the question and on the page.

**Result.** On the degraded pages that motivated this change, the reader located 317 answers. Committing to one mark or averaging only the visual features gave 320. The earlier Joint reader located 323. We retained the existing reader.

## What information reached attention?

- **Point** passes the embedding of the most probable mark and binary indicators of matching runs.
- **Mean** replaces the embedding with the mean over all pictured alternatives.
- **Runs** also averages the indicators of matches of length 1, 2, 4, 8 and 16. The first-occurrence calculation counts overlapping matches only once for the event that any one occurs.

All three use the same centers, spaces and weights. The means are exact under conditional independence of marks with those spaces fixed. The nonlinear reader can give different answers when applied to a mean and when applied separately to each possible page. Joint is the earlier implementation with different numerical choices and rejection rules. Qwen is a separate generator with a text answer. Its string match can receive credit without localizing a source.

## Two questions on each of 512 documents

Each language and genre contributes 256 questions. The four middle columns and total count exact answer locations for our readers. **Both** counts documents with two successes. **Spell** scores the proposed text on its own. Qwen has one string score, shown in the total column and broken down by collection. All conditions use the same [prior evaluation pages](../visual-reading/). PNG and JPEG use different renderings of the same material.

| View | Method | EN news | EN reviews | ZH news | ZH reviews | Total | Both | Spell | Pass s | Median ms | Qwen / pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PNG | Point | 153 | 72 | 62 | 24 | 311 | 68 | 284 | 1.005 | 7.43 | 38.86 |
| PNG | Mean | 151 | 74 | 62 | 24 | 311 | 65 | 284 | 0.944 | 7.65 | 41.34 |
| PNG | Runs | 152 | 74 | 61 | 24 | 311 | 65 | 284 | 0.939 | 7.02 | 41.59 |
| PNG | Joint | 152 | 76 | 62 | 24 | 314 | 65 | 287 | 4.723 | 35.54 | 8.27 |
| PNG | Qwen | 136 | 82 | 36 | 15 | 269 | 57 | — | 39.039 | 138.87 | 1.00 |
| JPEG | Point | 156 | 82 | 56 | 26 | 320 | 71 | 291 | 0.974 | 7.36 | 38.16 |
| JPEG | Mean | 157 | 84 | 54 | 25 | 320 | 71 | 291 | 0.950 | 7.23 | 39.11 |
| JPEG | Runs | 156 | 82 | 54 | 25 | 317 | 71 | 288 | 0.903 | 6.48 | 41.16 |
| JPEG | Joint | 156 | 83 | 58 | 26 | 323 | 71 | 294 | 5.142 | 37.47 | 7.23 |
| JPEG | Qwen | 131 | 80 | 42 | 17 | 270 | 50 | — | 37.173 | 136.54 | 1.00 |

Across 10,000 paired document resamples, the JPEG advantage of Runs over Point was −0.29 percentage points [−0.78, 0.10], and over Mean −0.29 [−0.68, 0.00]. The difference from the earlier Joint implementation was −0.59 [−1.07, −0.20]. In the clean view the changes against Point and Mean were both zero with intervals [−0.59, 0.59] and [−0.39, 0.39]. The 508 documents left after excluding pretraining matches gave mean location accuracy of 30.40% and 30.98% for Runs, weighting the four collections equally.

Erasing the question left 25 and 36 location matches out of 1,024. For intact questions the location differences against Qwen's string score were 4.10 [0.98, 7.23] and 4.59 [1.56, 7.71] points. Comparing spellings gave 1.46 [−1.66, 4.59] and 1.76 [−1.27, 4.79]. English reviews missed the required three-point quality margin even on location. Their lower limits were −10.55 and −6.64.

## How fast was the reader?

Each pass covers 128 individual calls on an RTX 4090 D, using one host thread. The table uses the median total time over three passes. The ratio of median individual latencies for Qwen and Runs was smaller, 19.8 on PNG and 21.1 on JPEG. Long Qwen replies affect the total time. Runs' 95th percentiles were 10.38 and 11.11 ms. Every request begins with image bytes and a question, redetects the page, runs the language model and returns the selected images and proposed spelling. The reader copies only the requested marks. Fixed projections, compiled execution graphs and the optical table can persist. No question, page or answer is reused between calls.

Point, Mean and Runs use the same 21,156,826 learned weights. All 2,304 timed repeats agreed with the original responses. The training-only check matched 32 of 32 interval decisions with maximum score drift below 0.000010. The new derived arrays occupy 37,704,360 bytes, in addition to the assets described in [the full model inventory](../visual-reading/). The GPU run took 147.8 seconds, including 12,288 answers with controls, and peaked at 493 MB of allocated GPU memory. Independent scoring and reconstruction took 153.1 seconds on one CPU. Individual pages, replies and grades remain private.

The fast execution strategy changes several operations together. We can retain its ideas for inference even though these data offer no accuracy advantage for uncertain matches. The next [training comparison](../reading-transfer/training.md) targets the ability to tell which of two answers belongs to a question, with the same number of learned weights.
