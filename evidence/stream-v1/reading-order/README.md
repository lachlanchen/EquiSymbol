# Where should a visual reader translate?

[Question and design](protocol.md) · [Learning the reader](../coherent-reading/) · [Learning the writer](../following-ink/) · [Software](../../../research/reading_order/) · [Application check](application.md)

The model answered 12 of 96 questions exactly after translating the whole page and 16 after selecting the short English strip. The latter route took about a third of the time. **Neither order qualified.** Giving the reader the published Chinese page instead raised the exact score to 41.

## One paragraph, two questions

We used the [English and Chinese XQuAD editions](https://github.com/google-deepmind/xquad) in the [cross-language reading study](https://aclanthology.org/2020.acl-main.421/). The two editions align by question identifier. [Fixed hashes](reservation.json) selected one paragraph in each of 48 articles and two questions per paragraph. The panel includes 0 pairs of identical normalized Chinese questions and 0 pairs with a shared normalized target. The project had used XQuAD previously. This is a comparison of two orders of reading a page with fixed components. It does not establish first exposure.

Every query begins with images. The camera creates a paired glyph stream for each. **Translate the page** writes Chinese once per English paragraph, then returns an interval from the new glyphs for each Chinese question. **Select then translate** finds the interval on the English original using the Chinese question. Only those selected glyphs enter the translator. Both have the same input. The next two comparisons have extra information. One asks in English before writing the selected answer in Chinese. The other supplies the Chinese translation of the entire page from the published edition.

| Method | Complete | Exact | F1 | Switched exact | Switched F1 | Both |
|---|---:|---:|---:|---:|---:|---:|
| Translate the page | 92 | 12 | 0.423 | 0 | 0.077 | 0 |
| Select then translate | 76 | 16 | 0.392 | 0 | 0.056 | 3 |
| English question | 76 | 20 | 0.500 | 0 | 0.052 | 4 |
| Published page | 94 | 41 | 0.667 | 0 | 0.084 | 6 |

Exact compares a normalized Chinese reply to its listed reference alternatives. F1 compares character counts including repetitions. Complete and Exact have denominators of 96, Both counts two exact Chinese answers out of 48 pairs. Switched scores the reply to the other question on the same page. Any missing input or unfinished step counts as a failure. The page-first order minus selection-first gave -0.042 [-0.125, 0.031] in exact fraction and 0.031 [-0.062, 0.126] in F1. 6 questions were exact only with page translation and 10 only with selection first.

| Method | Exact over switched | F1 over switched |
|---|---:|---:|
| Translate the page | 0.125 [0.073, 0.188] | 0.346 [0.276, 0.414] |
| Select then translate | 0.167 [0.083, 0.260] | 0.336 [0.250, 0.426] |
| English question | 0.208 [0.125, 0.302] | 0.448 [0.360, 0.533] |
| Published page | 0.427 [0.344, 0.510] | 0.583 [0.504, 0.660] |

Intervals resample 48 articles with their paired questions 10,000 times using PCG64 seed 30270301. They are unadjusted 95% percentile intervals.

Correct answers fell to zero when we scored each answer against the other question. Both orders beat that switch. Their direct comparison includes zero for both measures. Selection first had more exact answers and page translation had slightly higher character overlap.

## Can the required answer still be written?

The Chinese reference answer occurs as a continuous normalized string in 43/96 actual translations, including 41/96 from complete pages. A reader constrained to a substring cannot return the exact reference if the wording never appears. This tests literal reachability. Alternative translations of names, dates or phrases may be reasonable.

When the model selected first, it found the exact English answer with a Chinese question 38/96 times and got both that selection and the Chinese answer right 16/96 times. With the English question, the corresponding counts were 53/96 and 20/96 respectively.

The reader found the right English span 15 more times when we asked in English. Only four more translated answers matched the Chinese reference. Even with the published page, the reader gave two exact answers on just six articles.

## What has to run

| Method | Writings completed | Sections | Decisions | Capped sections | Seconds |
|---|---:|---:|---:|---:|---:|
| Translate the page | 46 | 230 | 12383 | 2 | 169.26 |
| Select then translate | 76 | 76 | 631 | 0 | 58.07 |
| English question | 76 | 76 | 596 | 0 | 57.77 |
| Published page | — | — | — | — | 62.23 |

There are 48 full translations or up to 96 short ones. Decisions include glyphs and natural stops. The timing shares the completed translation between the two questions. Common acquisition of the English page and two Chinese questions took 69.44 s. 48 of 48 such triples were fully acquired. Extra English questions or published Chinese page acquisition, verification and loading are outside the method seconds. See [measured execution](outputs.json) for the complete run. The [replay](verification.json) reopened 486 responses. The [independent audit](audit.json) inspected the [paired scores](score.json).

The English page and Chinese question exceeded the reader's combined 960-mark limit on 20 requests. Page translation reduced the length but two sections reached the generation limit. The verifier traced 59,710 original crops to the pictures and 13,230 written marks to their actions. Its first pass sent a packet map to the crop check. We fixed the lookup and reran verification against the original answers without changing any model call.

## Application

Both orders replayed six complete calls and two refusals on the first eight real queries. On the [authored library notice](examples/desktop-page-0.png), the first path wrote 绿街图书馆 and the [other](examples/desktop-quote-0.png) wrote 绿色街道图书馆. On [Friday](examples/desktop-page-1.png) both gave 城市博物馆. We then changed the meeting to Thursday but left Tuesday in the question. [Both](examples/desktop-page-2.png) [routes](examples/desktop-quote-2.png) still supplied a library. A correct name need not answer the question.

The [saved page](examples/desktop-page-0-middle.eqr) served both questions. Its highlight identifies the entire source section used to translate the answer. It spans 134 marks here. The [other view](examples/desktop-quote-0-middle.eqr) selects an English strip of 20 marks before writing. Support checking was off. The writer also failed its own adoption rule, so neither path is a default.

The test material and replies remain private. The [desktop and mobile views](examples/) show separate authored inputs. The [browser record](browser.json) binds the original runs.
