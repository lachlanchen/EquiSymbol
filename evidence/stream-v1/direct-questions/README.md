# Answering a short question from memory

[Protocol](protocol.md) · [Selection](panel.json) · [Training](ask.json) · [Scores](grade.json) · [Independent reconstruction](check.json)

The learned writer returned **94 whole answers in 768** from typed questions and **94 in 768** from print. Its fixed counterpart returned 41 in each condition. Although the exact match rate more than doubled, it reached only 12.2%. A question with no supporting evidence still carries a high risk of a wrong answer.

The comparison uses 256 further [MKQA](https://aclanthology.org/2021.tacl-1.82/) questions in English and two varieties of Chinese. We withheld two earlier 96-group panels. Every question has a typed and a printed version. Each visual writer sees only the question in glyphs and a short fixed instruction. The picture is a new typesetting, with a Traditional Chinese face for the Taiwan text. The same question underlies all six renderings.

## What came back

| Input | Writer | EN | SC | TC | Total | Trio | Shift | Stop | Missing | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Typed | Text | 23 | 13 | 10 | 46 | 4 | 0 | 763 | 0 | 0.1633 |
| Typed | Fixed | 23 | 13 | 5 | 41 | 2 | 0 | 751 | 0 | 0.1531 |
| Typed | Learned | 58 | 26 | 10 | 94 | 6 | 0 | 764 | 0 | 0.2270 |
| Print | Text | 23 | 13 | 6 | 42 | 2 | 0 | 765 | 0 | 0.1534 |
| Print | Fixed | 23 | 13 | 5 | 41 | 2 | 0 | 750 | 0 | 0.1523 |
| Print | Learned | 58 | 26 | 10 | 94 | 6 | 0 | 763 | 0 | 0.2297 |

EN, SC and TC count whole normalized answers matching a publisher alias after a natural stop, out of 256 per language. Trio requires all three. Total and Stop have denominator 768. Shift substitutes answers to the next question within the same language, leaving every output unchanged. Missing includes requests without an output record. A correct alias cannot establish a well-founded belief. Omitted aliases can penalize a sound paraphrase.

Text uses the original [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) with its own dialogue template on typed wording and the camera's proposed reading. Fixed uses our projection of that body onto pictured runs. Learned adds a single query and value update. Each writer sees the same instruction. The visual writers stop at 128 marks, the text model at 128 tokens. These costs are on different scales.

## Paired changes in whole answers

| Input | Comparison | Gains | Losses | Points | Lower | Upper |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Typed | Learned minus Fixed | 60 | 7 | 6.90 | 4.56 | 9.38 |
| Typed | Learned minus Text | 60 | 12 | 6.25 | 3.91 | 8.72 |
| Typed | Fixed minus Text | 0 | 5 | -0.65 | -1.30 | -0.13 |
| Typed | Learned minus displaced | 94 | 0 | 12.24 | 9.51 | 15.23 |
| Print | Learned minus Fixed | 60 | 7 | 6.90 | 4.56 | 9.38 |
| Print | Learned minus Text | 60 | 8 | 6.77 | 4.43 | 9.24 |
| Print | Fixed minus Text | 0 | 1 | -0.13 | -0.39 | 0.00 |
| Print | Learned minus displaced | 94 | 0 | 12.24 | 9.51 | 15.23 |

The intervals are paired 95% percentiles over 10,000 draws of the 256 groups. A gain or loss counts a single language response. The differences and limits use percentage points.

Adaptation changed the form of the response. The typed answers shortened from 24,684 to 6,015 characters in aggregate. Whole matches increased by 53, yet mentions of a valid answer anywhere in the reply fell from 137 to 115. In print mentions fell from 136 to 114. All three versions were exact in just six of the 256 groups under either input condition. Improvements in concise recall do not establish an equivalent increase in factual knowledge.

| Input | Learned minus Fixed | Gains | Losses | Points | Lower | Upper |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Typed | English | 40 | 5 | 13.67 | 8.98 | 18.75 |
| Print | English | 40 | 5 | 13.67 | 8.98 | 18.75 |
| Typed | Chinese (mainland) | 14 | 1 | 5.08 | 2.34 | 8.20 |
| Print | Chinese (mainland) | 14 | 1 | 5.08 | 2.34 | 8.20 |
| Typed | Chinese (Taiwan) | 6 | 1 | 1.95 | 0.00 | 3.91 |
| Print | Chinese (Taiwan) | 6 | 1 | 1.95 | 0.00 | 3.91 |

## Input and supervision

All 256 English and 256 mainland Chinese questions were represented exactly when typed, compared with 48 Taiwan questions. For print the counts were 253, 238 and 44. The original visual alphabet could not express 411 marks in 208 typed Taiwan questions and 369 marks in 191 of their reprintings. We examine reading and writing coverage in [a separate test](../question-alphabet/protocol.md).

Training retained 16,384 examples in two passes. Across 694 updates the model saw 32,768 requests. We used training pages of [NaturalQuestionsShort in MRQA](https://aclanthology.org/D19-5801/) and [DuReader robust](https://aclanthology.org/2021.acl-short.120/), keeping a source question and an addressed short answer. We screened identifiers and normalized questions against all MKQA questions in the three languages. This prevents direct matches under those rules. Shared entities, paraphrases and prior exposure during large-model pretraining are possible.

## Per-language results

| Input | Language | Writer | Whole | Mention | Stop | Empty | No aliases | F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Typed | English | Text | 23 | 79 | 255 | 0 | 0 | 0.2031 |
| Typed | Chinese (mainland) | Text | 13 | 43 | 255 | 0 | 0 | 0.1565 |
| Typed | Chinese (Taiwan) | Text | 10 | 29 | 253 | 0 | 0 | 0.1301 |
| Typed | English | Fixed | 23 | 73 | 244 | 0 | 0 | 0.1974 |
| Typed | Chinese (mainland) | Fixed | 13 | 42 | 253 | 0 | 0 | 0.1557 |
| Typed | Chinese (Taiwan) | Fixed | 5 | 22 | 254 | 0 | 0 | 0.1063 |
| Typed | English | Learned | 58 | 66 | 256 | 0 | 0 | 0.3230 |
| Typed | Chinese (mainland) | Learned | 26 | 33 | 256 | 0 | 0 | 0.2227 |
| Typed | Chinese (Taiwan) | Learned | 10 | 16 | 252 | 0 | 0 | 0.1352 |
| Print | English | Text | 23 | 79 | 255 | 0 | 0 | 0.2030 |
| Print | Chinese (mainland) | Text | 13 | 42 | 255 | 0 | 0 | 0.1559 |
| Print | Chinese (Taiwan) | Text | 6 | 22 | 255 | 0 | 0 | 0.1015 |
| Print | English | Fixed | 23 | 73 | 244 | 0 | 0 | 0.1988 |
| Print | Chinese (mainland) | Fixed | 13 | 41 | 253 | 0 | 0 | 0.1551 |
| Print | Chinese (Taiwan) | Fixed | 5 | 22 | 253 | 0 | 0 | 0.1030 |
| Print | English | Learned | 58 | 66 | 256 | 0 | 0 | 0.3230 |
| Print | Chinese (mainland) | Learned | 26 | 32 | 256 | 0 | 0 | 0.2262 |
| Print | Chinese (Taiwan) | Learned | 10 | 16 | 251 | 0 | 0 | 0.1399 |

Each line has 256 requests. Mention allows a matched alias inside the reply. Empty includes unavailable answers. We report mean overlap F1 separately. No item with an unavailable score gains credit.

## Use and cost

The learned comparison passed the criteria for testing an optional direct-answer mode. Prefer the passage reader when a document can be supplied. A wrong one-word answer has no warning built into its appearance. Even when a short answer matches, this comparison cannot establish its evidence or current validity.

We opened the scoring key only after closing the replies. The independent reconstruction checked 4,608 outcomes, including 60 intervals. The largest discrepancy in rates and limits was 1.39e-17. One CPU core, no swap and one RTX 4090 D for the GPU stages. Host memory is the process group peak. GPU memory is peak allocation. Energy covers the whole board, including other activity on that device.

| Stage | Wall s | CPU s | Host GiB | GPU GiB | Board Wh |
| --- | ---: | ---: | ---: | ---: | ---: |
| [panel](panel.json) | 15.23 | 15.18 | 0.87 | — | — |
| [observe](observe.json) | 66.36 | 10.45 | 1.43 | — | — |
| [course](course.json) | 44.73 | 44.58 | 1.31 | — | — |
| [preflight](preflight.json) | 41.21 | 29.26 | 3.76 | 12.35 | 0.97 |
| [ask](ask.json) | 207.45 | 195.77 | 6.13 | 12.35 | 14.91 |
| [emit](emit.json) | 156.93 | 145.55 | 3.93 | 9.59 | 8.10 |
| [reopen](reopen.json) | 28.51 | 28.42 | 1.37 | — | — |
| [plain](plain.json) | 105.89 | 93.64 | 5.36 | 8.20 | 5.54 |
| [greedy](greedy.json) | 93.58 | 82.40 | 4.68 | 8.09 | 4.76 |
| [grade](grade.json) | 1.80 | 1.74 | 0.96 | — | — |
| [check](check.json) | 1.53 | 1.51 | 0.58 | — | — |

[Visual instruction](../../../equisymbol/direct_questions/) · [Training and evaluation](../../../research/direct_questions/)

## Greedy control and output integrity

The [decoder record](decoding.md) explains an unscored text run in which the library restored sampling. Its cost is listed under [plain](plain.json). The corrected text run checked all 24,229 decisions including stop tokens against the actual largest score. The visual replay reconstructed all 3,072 replies from 61,696 returned marks and checked 31,776 decisions. The four-billion-weight model is a pretrained dependency. The training step changed 1,474,560 parameters, using 170.1 s of optimization and 207.4 s in the fit process.
