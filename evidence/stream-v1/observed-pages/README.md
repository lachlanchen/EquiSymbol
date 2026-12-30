# Reading questions about real pages, posters and screens

The whole-page writer returned 105 of 160 answers exactly. With the same questions on other pictures it returned two. It read 26 of the 32 captured documents exactly, compared with none for the compact readers alone. An option that works on long printed passages can fail on a short field in an unfamiliar layout.

## What we sent

We used the original questions and pictures of [OCRBench v2](https://arxiv.org/abs/2501.00321), keeping six ways to read them separate. The [reservation](reserve.json) fixes 64 Chinese documents, 32 captured English documents, 32 film posters and 32 RICO interface screens. The same question went first or second to its own page and to another image from the same collection. All 1,920 requests used the installed HTTP client, with a fresh conversation for each. No example, answer choice, request for brevity or second try accompanied a question. The [source files](https://huggingface.co/datasets/ling99/OCRBench_v2) and answer files remain on the workstation.

| Reader | Chinese /64 | Captures /32 | Posters /32 | RICO /32 | All /160 | Swapped /160 | Similarity % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Page extract | 1 | 0 | 0 | 0 | 1 | 0 | 12.68 |
| Quotation | 1 | 0 | 0 | 0 | 1 | 1 | 1.92 |
| Windows | 2 | 0 | 0 | 0 | 2 | 1 | 4.14 |
| Guided | 25 | 23 | 22 | 20 | 90 | 2 | 72.71 |
| Whole page | 30 | 26 | 22 | 27 | 105 | 2 | 80.28 |
| Conversation | 0 | 0 | 1 | 0 | 1 | 0 | 12.77 |

Credit requires a complete stop, visible marks and the full spelling of an accepted response. We apply Unicode NFKC normalization, ignore case and remove whitespace. Punctuation and extra prose count. Similarity gives partial credit for edit distance to the closest reference, divided by the longer string length and subtracted from one. Failed replies and empty answers receive zero. This local rule measures concise transcription across four selected tasks. It is especially strict for the conversational reader. The benchmark uses its own scoring rules.

For a short answer, choose the whole-page writer when the full page is legible. Guided reading took 157 seconds in aggregate, down from 261, at a cost of 15 exact matches. Its largest deficit was on RICO screens, where the whole page gave 27 exact answers and the guided view gave 20. Both writers had 22 hits on film posters.

The first three methods are compact readers. They use a page field, a short quotation or a set of windows with the option to withhold an answer. Guided uses a small reader to frame the writer's view. Whole page gives the writer a larger image budget. Conversation is the ordinary route for a question with a picture attached. The last three call a pretrained Qwen3-VL-8B companion whose prior exposure is unknown.

## Does the right page help?

| Reader | Correct page minus replacement, pp | Correct page minus whole-page writer, pp |
|---|---:|---:|
| Page extract | 0.63 [0.00, 1.88] | -65.00 [-71.88, -58.13] |
| Quotation | 0.00 [-1.25, 1.25] | -65.00 [-71.88, -58.13] |
| Windows | 0.63 [0.00, 1.88] | -64.38 [-71.25, -57.50] |
| Guided | 55.00 [48.13, 62.50] | -9.38 [-14.37, -4.38] |
| Whole page | 64.38 [57.50, 71.25] | 0.00 [0.00, 0.00] |
| Conversation | 0.63 [0.00, 1.88] | -65.00 [-71.88, -58.13] |

The intervals use 10,000 two-record circular block draws within collections. Adjacent questions can share a picture through the displacement rule. All paired contrasts retain the same questions, including failures. These are descriptive 95% intervals. Answers can recur on other pages.

## What reached the user

| Reader | Ended | With marks | With spelling | Errors | Total s | Median ms | 95th percentile ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Page extract | 152 | 152 | 152 | 0 | 44.64 | 184.3 | 807.2 |
| Quotation | 147 | 147 | 102 | 13 | 224.67 | 567.4 | 5035.5 |
| Windows | 152 | 152 | 113 | 8 | 136.40 | 399.9 | 2900.6 |
| Guided | 159 | 160 | 160 | 0 | 157.36 | 809.3 | 1857.8 |
| Whole page | 157 | 160 | 160 | 0 | 261.45 | 1407.7 | 2855.8 |
| Conversation | 156 | 160 | 160 | 0 | 790.78 | 4033.5 | 10663.1 |

Each row covers 160 intact requests. Wall times include local client transport and different reply lengths on a resident service. Input rejection can be fast. A stop, a visible glyph and an accurate answer measure different events.

### Longer replies

An [exploratory recount](mentions.json) after scoring asked whether a completed visible reply contained an accepted spelling anywhere. The ordinary conversation gave a median of 128.5 normalized characters on the correct pictures, compared with nine for the whole-page writer. It contained an accepted string on 124 correct and one displaced image. Requiring at least three characters in the matching string gave 119 and zero. The corresponding whole-page counts were 115 and three at any length, 110 and one at three or more. These counts include exact replies. A mention can occur in a denial, a list of alternatives or an incorrect explanation. Extra prose alone disqualifies an exact match. Neither count establishes the accuracy of a full explanation.

### Reproduction

The first scoring pass stopped before writing any estimates. It treated publisher identifiers as array indices in the bootstrap. We [mapped the indices to the order of each comparison](https://github.com/lachlanchen/EquiSymbol/commit/635b90a1), retained the same random draws and used the original replies throughout. The independent calculation counts how many times each row occurs in a draw.

[Plan](protocol.md) · [Service](client.json) · [Answers and intervals](result.json) · [Independent recount](audit.json) · [Code](../../../research/observed_pages/)
