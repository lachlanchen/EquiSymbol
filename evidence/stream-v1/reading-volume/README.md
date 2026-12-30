# What the reader loses by choosing a page first

On both [LongBench MultiFieldQA](https://aclanthology.org/2024.acl-long.172/) collections, the same compact line camera and answer reader gave 23 exact answers if one page was chosen first and 72 if every page could compete. There were 350 questions. With a simpler distribution over the same pages the score was 68. The strongest evidence concerns reading across pages.

[Protocol](protocol.md) · [Selection](source.json) · [Print](render.json) · [Reader](../../../equisymbol/continuous_page.py) · [Aggregation proof](sufficient.md) · [Repeat measurement](repeat.md) · [All six runs](closure.json) · [Scores](result.json) · [Recount](check.json)

## What was on the screen

We printed the complete contexts of 112 English and 142 Chinese documents on 1,440 and 798 sheets. Each had up to 32 lines of 24-pixel Noto Sans CJK. The questions were typed. The renderer flagged 2,923 positions among 4,320,829 for unsupported characters. We kept them. The camera supplied the original crop and its proposed reading. Only the proposed glyphs enter comparison with the question. We retained every question. A second camera with a flat character table and a typed context provide controls. [Pair and Table](../paired-type/) were fixed before comparing the replies.

The original document contained at least one reference as a continuous run of normalized units for **46 of 150** English questions and **92 of 200** Chinese questions. English units are alphanumeric words, Chinese units individual alphanumeric characters. We use Unicode compatibility normalization and case folding. In Pair's readings of individual sheets the corresponding counts were 43 and 90. All but one of the 72 exact replies were quotations. The eight learned replies let the reader give a limited set of other answers. A source-only search has little room to answer questions that require a new explanation.

## The choice across sheets

Match selects one sheet with the learned paragraph index. Uniform puts equal prior weight on each owned starting position across all sheets. Sweep gives additional weight to sheets that share long consecutive runs of marks with the question. A question position votes in proportion to the square of the longest match there. Its vote splits across sheets in proportion to the number of such starts. All methods keep distinct addresses for quotations, pool the same learned reply across the selected sheets and make one final decision. Three uses up to three sheets in descending attention order.

| Input | Questions | Match | Uniform | Sweep | Three | Sweep exact | Exact with another document |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pair, English | 150 | 16.79 | 35.43 | 35.43 | 34.24 | 26 | 0 |
| Pair, Chinese | 200 | 20.61 | 41.25 | 42.04 | 42.35 | 46 | 0 |
| Table, English | 150 | 17.35 | 35.52 | 35.22 | 34.10 | 26 | 0 |
| Table, Chinese | 200 | 20.55 | 40.56 | 42.13 | 42.37 | 44 | 0 |
| Typed, English | 150 | 17.72 | 35.44 | 36.53 | 35.81 | 26 | 0 |
| Typed, Chinese | 200 | 20.17 | 41.14 | 42.39 | 42.70 | 45 | 0 |

Columns from Match to Three give answer overlap F1 on a 100-point scale, averaged by document. Exact counts compare the entire normalized answer against any reference. Neither endpoint measures meaning. The source controls used the next distinct document in each language with wraparound. All 350 primary questions produced a packet in each of seven conditions. Each of three input types contributed 2,450 outcomes.

## What the comparison supports

Weighting languages equally, Sweep gained **20.04** F1 points over Match (paired 95% interval 15.92 to 24.31) with Pair. Against Uniform the difference was **0.39** (−1.12 to 1.90). We resampled whole documents 10,000 times. We also screened for whole matching questions or contexts and shared passages of 47 normalized characters in the supervised sources. Retaining only the 102 English and 131 Chinese documents without a flag gave differences of 20.96 (16.62 to 25.39) and 0.31 (−1.35 to 1.91). This screen cannot exclude every earlier exposure.

On the first 12 documents in each language, median read times after opening for Three and Sweep were 209 and 1,090 ms in English, 99 and 124 ms in Chinese. The English lower limit for Three minus Sweep was −4.03 points. The planned tolerance was two points. The primary rule for an attention gain also failed against Uniform. Match remains in place. An independent test of the simpler full-document comparison can now ask how much is gained by removing the single-page decision alone.

## Reproducibility

Use the [fixed archive](https://huggingface.co/datasets/zai-org/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672) and the [study programs](../../../research/reading_volume/). The acquisition jobs on one RTX 4090 D took 422 and 162 seconds for Pair, 431 and 162 for Table, and 365 and 132 for typed input. They include full archival checks and multiple controls with shared work. The [recount](check.json) agreed on 7,350 outcomes. It reconstructed 1440 intervals with maximum absolute difference below 4.3 × 10⁻¹⁴. Its first invocation passed a one-item list where a single digest was expected and stopped at the file check. We corrected the invocation and verified the same result digest. Source text, images and individual answers remain private.
