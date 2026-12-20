# Finding the drawings and reading their order

[Decision](result.json) · [Training](method.md) · [Question and page test](protocol.md) · [Local browser check](browser.json) · [Ordering errors](omissions.json)

A request for the history of 水 may call for six drawings. The [opening reader](../visual-library/) had never had to return more than two historical pictures. We continued it on 8,192 questions, retaining a mixture of English and Chinese entries. In a second continuation some of the stages disappeared from the training pages. Both used the same pretrained Qwen3-VL-2B-Instruct backbone, with 6,225,920 trainable parameters in its last ten blocks. The final updates took 897 and 884 seconds on one RTX 4090 D. Each ran 1,024 steps. No intermediate checkpoint entered the comparison.

A new set of 128 character families supplied 523 drawings. Ask for all stages in each direction, in each of English and Chinese. Each full reply requires the correct heading, the original pictures in the requested order and a natural stop. The order is the catalogue's convention. It cannot establish historical succession or a date. Each pair below requires both replies on one character in one language.

| View | Original | Whole pages | With deletions |
|---|---:|---:|---:|
| From the pictured question, out of 256 pairs | 0 | 4 | 2 |
| Given the right page | 0 | 8 | 3 |
| Given the page with rows moved | 0 | 10 | 2 |
| Given the page with one internal stage deleted | 0 | 46 | 31 |
| Given the page with all historical stages deleted | 0 | 0 | 251 |
| Given the page with captions hidden | 0 | 0 | 0 |
| Earlier character questions, out of 256 pairs | 134 | 106 | 110 |
| Earlier word questions, out of 192 pairs | 162 | 167 | 168 |

The preselected training with deletions learned to stop immediately on **507/512** individual empty pages. From the question alone it returned 37/512 complete histories. It found the heading on 332. On earlier character questions the paired change against the original was −9.4 percentage points (95% family interval −14.1 to −4.7). The [registered decision](protocol.md) failed. Neither continuation replaces the general book reader.

## Why more instructions were insufficient

After scoring, we [compared multisets of the emitted marks](../../../research/script_history/omissions.py) against the requested originals on the correct page. With deletions the model returned all the right pieces with the right multiplicities and stopped in **465/512** questions. Only 62 were ordered correctly. In the other 403 the order alone was wrong. Whole-page training found the right set on 494 and ordered 86 correctly. The effect grows with length. With deletion training and the right page, 45/224 individual three-stage answers succeeded, against just 1/80 six-stage answers.

The [browser exercise](desk.md) kept the first result for every request for twelve familiar characters. Explicit quotation found 21/24 headings. Automatic selection chose quotation on 17/24 attempts. Neither completed a single history, despite coverage on all twelve. An answer containing a real illustration can still be wrong. The original streams and private book pages remain on the workstation. Public records include training logs, source digests, [all release identities](freeze.json) and measurements.
