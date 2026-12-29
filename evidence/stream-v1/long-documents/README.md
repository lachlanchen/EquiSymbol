# Finding the page and answering the question

A person looking for a claim in an unfamiliar document can inspect five suggested pages. A program giving one answer has less room for error. With typed questions the external page encoder brought the cited page into the first five on **97 of 112** requests. It put it first 66 times. Only **30** requests returned that page together with a complete matching answer.

We read 64 unabridged reports, 3,645 pages in all, with the [frozen rule](protocol.md) for the [published PDFs and V2 corrections](enrollment.md). We kept all three impossible addresses in the denominator even though no page in those files could earn credit. This is a restricted transfer study. The exact wording test can miss a true paraphrase. We do not know what these pretrained companions saw during training.

## One answer per question

The columns headed “First five” and “First ten” count requests with the cited page among those suggestions. The answer column requires a natural stop and equality of the entire reply after Unicode normalization, case folding and whitespace collapse. “Both” requires the right first page **and** the answer. All counts use the original 112 requests.

| Page method | First | First five | First ten | Answer | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native page reader | 19 | 52 | 66 | 14 | 10 |
| Adjacent pairs | 12 | 29 | 55 | 9 | 6 |
| Optical runs | 21 | 48 | 69 | 18 | 12 |
| 2B, pictured question | 63 | 91 | 98 | 36 | 29 |
| 2B, typed question | 66 | 97 | 100 | 34 | 30 |
| Pictured and optical ranks | 46 | 80 | 98 | 25 | 20 |
| Typed and optical ranks | 47 | 87 | 101 | 26 | 21 |
| Page supplied | 109 | 109 | 109 | 44 | 44 |
| Page displaced | 0 | 0 | 0 | 7 | 0 |

The [answer writer](write.json) uses the same Qwen3-VL-8B-Instruct companion throughout. It saw the question and one page image. The page indexers did not read the PDF text. The small visual reader alone did not write these answers. The two controls supplied the annotated page or shifted it by half a document. On 109 real pairs, 38 replies matched only with the annotated page and one only after displacement. With each of the 64 documents weighted equally in the full cohort, the difference was 32.0 percentage points (paired 95% percentile interval 21.9 to 42.2).

The external encoder passed the rule for **page finding** with either question format. Its typed result improved first place on 51 requests and lost four against native page search. The difference with equal document weights was 41.4 points (29.7 to 53.1). The combined page and answer gained 20 and lost none (17.2 points, 10.9 to 24.2), but the resulting 25.0% document mean still failed the majority requirement. No route passed the rule for complete answers. Combining optical runs with encoder ranks, useful for [printed dictionary headings](../reading-paths/), displaced good pages here.

## What the measurements include

[Native indexing](native.json) took 226.2 seconds for 4,770,550 marks. [External indexing](vectors.json) took 1,053.1 seconds, including image preparation. Its median encoder call on an already prepared question took 10.9 ms typed or 23.6 ms pictured. Writing a complete reply took a median 1.53 seconds with a 2.05-second 95th percentile. These times describe separate phases on one RTX 4090 D. Searching a warm index avoids the initial processing of the PDF.

We stored all [rankings](rank.json) before opening the controls. Repeated questions on the same page within one comparison shared a single physical call. The [output archive](seal.json) binds 514 actual calls to 1,002 conditions with 3,215 generation steps. [Results](result.json) include every indicated source category, the separate valid-address calculation and the less restrictive earlier book score. The [independent replay](check.json) covered all 784 rankings and 66 intervals. Original document, question and response files remain private.
