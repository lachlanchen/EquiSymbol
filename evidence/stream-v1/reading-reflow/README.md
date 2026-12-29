# A different camera recovers words across line endings

The camera change brought the number of exact English answers on fresh clean print from 30 to **41 of 128**, the same count as on typed input. On the same pages the number of correct refusals fell from 73 to 71. The lower confidence limits for mean accuracy and refusal retention missed the [specified requirements](protocol.md). The [Joint reader](../reading-windows/) remains the default passage model.

## What changed

An English word boundary often falls outside a line. Even with the right characters the reader can see two words run together. On pages with frequent blanks, the new camera can reserve a rectangle of light paper to the right of a line. It gives that gap an address on the input. On the 128 further English pages in clean print this alone restored 3,368 of 3,497 missing spaces and introduced no false gaps. It changed four wrong positive answers to correct and five correct ones to wrong. The mean across answer and refusal accuracy stayed at 40.23%.

We then retrained only the 671,813 optical parameters. [Point](point.json) places one supervised event at a designated site. [Region](region.json) sums the probability of exactly one correct event anywhere in a small set of sites. The [derivation](optics.md) gives both the empty background factor and the sum over disjoint alternatives. Each camera restored all 3,497 spaces. Point reduced the number of edits on 231,915 visible characters from 1,457 to 104, Region to 139. On the full stream of 278,049 marks including spaces, the respective totals were 6,306, 232 and 267. Counting answers instead of edits, Region gained one over Point and lost none, with a paired 95% interval of 0 to 2.34 percentage points. There is no demonstrated advantage for the more complex training objective.

Both refits started from the same original eye, [training pictures](strips.json) and draw order. Each used 131,072 bands of 24 original marks drawn from 162,549 training requests, 16,384 updates and 12,582,912 band presentations. No question or answer entered the optical objective. The [selection](reserve.json), [training rule](learning.md) and [preflight](preflight.json) preceded the first retained update. On one RTX 4090 D optimization took 118.9 and 176.9 s. The two job intervals used 30.27 and 47.47 kJ on the board, with peak allocated device memory of 4.15 and 4.81 GiB. The answer network, score cutoffs, glyph register and number of deployed parameters stayed fixed.

## What the readers answered

For each new passage one question has an answer and one is unanswerable. Entries give the number of exact positive replies, correct refusals and passages where **both** decisions were correct. Spelling ignores whitespace. A cap counts as a failure. The earlier 128 English and 128 Chinese passages enter a separate repeated analysis.

| Further passages | Original | Gap rule | Point with gaps | Region with gaps | Region alone | Typed | 8B |
|---|---|---|---|---|---|---|---|
| English 128, clean | 30 / 73 / 16 | 29 / 74 / 16 | 40 / 70 / 22 | 41 / 71 / 22 | 38 / 68 / 18 | 41 / 67 / 19 | 6 / 85 / 4 |
| English, reduced JPEG | 35 / 70 / 17 | 36 / 74 / 23 | 41 / 70 / 21 | 43 / 70 / 23 | 40 / 69 / 19 | | |
| English, serif | 38 / 74 / 21 | 41 / 69 / 22 | 41 / 71 / 22 | 41 / 71 / 22 | 40 / 74 / 21 | | |
| Chinese 124, clean | 80 / 101 / 62 | 80 / 101 / 62 | 84 / 100 / 65 | 85 / 100 / 65 | 85 / 100 / 65 | 84 / 100 / 65 | 61 / 65 / 37 |
| Chinese, reduced JPEG | 81 / 101 / 64 | 81 / 101 / 64 | 84 / 100 / 65 | 84 / 100 / 65 | 84 / 100 / 65 | | |
| Chinese, serif | 79 / 100 / 61 | 79 / 100 / 61 | 82 / 100 / 64 | 79 / 101 / 62 | 79 / 101 / 62 | | |

On clean English pages Region with gaps gained 16 and lost five positive replies relative to Original. The change was +8.59 points [1.56, 15.63]. The change in correct refusals was −1.56 [−7.81, 4.69] and the mean gain was 3.52 [−1.17, 8.20]. It kept 41 of 45 exact proposals. Exact released locations rose from 38 to 39 on the half-ink criterion. A spelling can match at another occurrence. Neither further English print condition showed a strictly positive lower limit for answers. On clean Chinese pages the mean rose by 1.61 points [0.40, 3.23]. On Chinese serif pages visible edits increased from 298 to 1,137 despite unchanged answer totals. Each paired interval uses 10,000 draws of entire English article or Chinese case groups. Comparisons beyond the registered primary are descriptive.

The earlier pages motivated the change. On those clean English pages the score moved from 29 / 89 / 17 to 47 / 87 / 29 and on Chinese pages from 92 / 108 / 80 to 96 / 108 / 82. See [all outputs and paired estimates](result.json). The complete source text, checkpoints and answer streams stay on the training machine.

## Speed and scope

The 31.6M reader with Region took 2.275 s for 248 fresh Chinese requests. Qwen3-VL-8B took 284.577 s, a ratio of **125.1** [113.2, 137.8]. The unchanged native reader already gave 129.7 [114.7, 144.7] on these questions. On 256 fresh English requests Region took 4.080 s against 300.760 s, a ratio of 73.7 [68.9, 78.8]. The 8B model had eight caps in English and four in Chinese. The English refusal difference versus 8B was −10.94 points [−20.31, −1.56]. The Chinese comparison again passes the hundredfold criterion. A bilingual claim fails. A different earlier 256-question short test gave speed ratios of 139.7 and 147.1 with the original model but missed the quality requirement.

Each warm serial request starts with compressed page bytes and a question and ends with the synchronized model response. The 4.25 and 41.26 s model loads and 3.62 and 3.75 s first runs are separate. Peak allocated memory across the [Region](read-region.json) and [8B](read-general.json) jobs was 331 MiB and 17.11 GiB. The dedicated reader was trained for this domain and can only return a quotation or decline. The 8B writer answered with a fixed instruction. The ratio does not measure general dialogue, training, or an advantage over a comparably trained text extractor.

The [pictures](pictures.json) were typeset from the development sections of [QuAC](https://quac.ai/) (CC BY-SA 4.0) and [CJRC](https://arxiv.org/abs/1912.09156). The Chinese passages are judicial texts with a narrow range of document styles. All further passage and group counts precede generation. For reproducibility see the [implementation](../../../research/reading_reflow/), the [output archive receipt](seal.json) and the [second calculation](check.json). The second calculation checked 16,248 fresh calls and 1,024 reused decisions, compared 11,052,615 mark positions and reproduced all 10,532 numerical comparisons.
