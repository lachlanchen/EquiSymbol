# Where is the result in the original PDF?

The first whole-paper transfer missed its qualification criterion. The reader opened all 44 PDFs. On development, only 35 of 148 questions across 21 articles had a reference passage we could locate under the strict rule. The minimum was 24 articles. Even on those 35 questions, Match found a supporting region among the first five only four times.

[Protocol](protocol.md) · [Selection](reserve.json) · [Acquisition](downloads.json) · [Reading](read.json) · [Packet verification](seal.json) · [Scores](result.json) · [Independent check](check.json)

The source is the development portion of [QASPER](https://aclanthology.org/2021.naacl-main.365/) and corresponding PDF editions from [arXiv](https://arxiv.org/). These questions were already studied with [supplied paragraph boundaries](../scientific-reading/). The inputs here are new. No labels or PDF character data enter the reader. It renders 475 pages, finds 10,853 blocks, loses 173 of them and proposes 1,304,165 marks. Both actual rankers searched the same observed glyphs. The learned 4,737-parameter ranker uses a separate optical and language model. We repeated the scoring with each paper's next different question on the 144 eligible questions.

The region test uses the first five passages. The page test uses the first five distinct pages in the full ranking. Multiple high-ranked passages on one page can change which pages are eligible.

| Input and ranker | Questions | Region at one | Region within five | Page within five | Exact short answer | Answer and its annotator's evidence at one |
|---|---:|---:|---:|---:|---:|---:|
| Original pixels, Match | 148 | 2 | 4 | 24 | 13 | 1 |
| Original pixels, BM25 | 148 | 0 | 6 | 26 | 14 | 0 |
| Original pixels, different question | 144 | 0 | 1 | 22 | — | — |
| Supplied paragraphs, Match | 148 | 36 | 74 | — | 15 | 6 |

For scoring only, the auditor accepted a unique full occurrence in one PDF page's text after normalization. A region had to contain at least half its located character centers. Of 373 references, 65 could be located, 259 were absent under that rule, 47 were figures and two were short. A PDF can differ from the annotated edition, and its internal text order can differ from reading order. Unlocated references earn no region credit. Differences across the two input formats therefore include measurement and layout differences. The [paper-weighted contrast](result.json) for Match over visual BM25 was −1.39 percentage points (95% interval −3.98 to +0.61). The free reply alone often fails as evidence of correct passage selection.

The single RTX 4090 D run indexed the pages in 102.5 s. The whole-board counter recorded 16.19 kJ from before restoration through the output archive. This includes both rankers and their replies, excludes CPU energy and excludes a failed initial assertion on the first query. That assertion checked the wrong object for candidate validity. No completed paper or labels were available before its correction. Verification reconstructed the submitted crops, masks, rankings and returned glyphs. The independent check recovered all 148 scores and 13 intervals.

## Avoid computing a mean the reader discards

The visual index uses the winning character, gap override and query probabilities. The value-weighted mean in the CPU alphabet lookup is unused at this interface. A [projected view](../../../equisymbol/paper_projection.py) omits those value columns while preserving score reductions. This optimization does not apply to a layer consuming the mean. See the [registered check](projection.md), [alternating passes](projection.json), [ordinary application](practice.json) and [projected application](repeat.json).

On four engineering articles (43 pages, 15 questions) one CPU spent 448.74 s indexing and 36.73 s finding answers with the original implementation. The projected view took 61.55 s and 9.36 s. Total elapsed time for indexing and answering fell from 485.48 s to 70.90 s, **6.85 times faster**, excluding restoration. All 293 exported files matched byte for byte. The separate alternating warm test on the first paper took 60.52 and 7.89 s in medians. The saved GPU results above are unchanged. These timings give no evidence of better answers.

The search is experimental. Inspect the original rectangles beside any proposed answer. Full papers, author text, raw cropped images and review traces remain local.
