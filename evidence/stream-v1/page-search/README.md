# Find the right page before writing an answer

Each of 320 pages came with two different question images. For **109 pages** the new index ranked the intended source first for both questions. The same scoring rule on standardised visual vectors found 43. Ink then answered both questions correctly from the intended pages in **65** cases. Given the sources at the start, it had answered 145 pairs correctly. Source retrieval passed the registered comparison. The complete reading task passed only on dictionary entries.

[Design](protocol.md) · [Eight Lean results](theory.md) · [Fitted weights](../../../models/glyph-stream/page-search/alphabet.safetensors) · [Full counts](result.json) · [Independent recount](recount.json)

## A small code for each patch

An ordinary language query enters the search as a printed image. A PDF enters page by page as pixels. The indexer keeps no transcript. Sixteen independent alphabets each select one of sixteen equally spaced symbols for a page patch. The question retains its soft probabilities. Each question patch finds its highest-scoring page patch. The mean of these best scores determines the page. All sixteen choices at a patch must match against the same question patch. Different parts of a question can choose the same patch of a page. This adapts the late interaction of [ColPali](https://arxiv.org/abs/2407.01449) to a discrete page code.

The complete [fit](fit.json) used paired pictures of 5,632 pages and 11,264 questions, including one duplicate question image. The correct page was the only supervision. The same 4,096 by 256 matrix projects questions and pages. With frozen Qwen3-VL-8B-Instruct visual features, six passes of 16 pages took 2,112 updates. The forward pass used actual hard choices and the derivative of their soft probabilities. The [setup check](fit.json) reproduced the first update and compared the code lookup and the soft derivative with explicit alternatives. These controls do not make the straight-through derivative an unbiased gradient of discrete selection.

## Retrieval and writing

Counts below require **both** questions to pass on a page. The page chosen for one question cannot influence the next one. Each search used its full collection. There were no duplicate page images within either partition and no identical complete images between the two. The material comes from a previously studied development panel. Exposure of the inherited model is unknown.

| Collection | Pages | Direct | Untrained | Dense | Eight bytes | Next questions | Given answers | Joint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| English passages | 128 | 26 | 14 | 37 | 42 | 0 | 68 | 28 |
| Chinese passages | 128 | 12 | 5 | 35 | 25 | 0 | 32 | 6 |
| English dictionary entries | 64 | 5 | 2 | 34 | 42 | 0 | 45 | 31 |
| **Total** | **320** | **43** | **21** | **106** | **109** | **0** | **145** | **65** |

Direct compares visual vectors. Untrained keeps the initial random projection. Dense retains the fitted soft probabilities. The eight-byte code keeps their modes. Next questions substitutes the next page’s question images. Given answers counts exact answer pairs from the earlier run with the intended page. Joint requires both sources and answers to be correct with learned search. The page paired with a question in the original material defines its source, even if a second page would support a useful answer.

Ten thousand paired resamples of pages within collections gave the following 95% intervals for differences in retrieval accuracy.

| Eight-byte code compared with | Gained pairs | Lost pairs | Change in percentage points | Paired interval |
|---|---:|---:|---:|---:|
| Direct | 71 | 5 | +20.63 | +16.25 to +25.00 |
| Untrained | 92 | 4 | +27.50 | +22.81 to +32.19 |
| Dense | 31 | 28 | +0.94 | −3.75 to +5.63 |

The result cleared the pooled five-point loss margin against dense scoring. Chinese alone lost ten pairs. Equal totals can conceal changes in which questions succeed. Across the 640 individual searches the dense and packed winners agreed 333 times. In 155 cases the [path certificate](theory.md) also proves that **every** linear mixture of the two patch scores gives the same first page.

The [compact index](rank.json) found 322/640 individual first pages, with no top ties, 440/640 within five and mean reciprocal rank 0.590. All 640 replies closed naturally. Ink returned 229 correct individual answers, 221 with the intended page, compared with 403 given the intended pages. Where the two input pictures were identical, the input record matched 322/322 times, the full action trace 314/322 and the displayed glyph packet 317/322. Changing batch placement can change an autoregressive answer. The [independent check](recount.json) covered 3,200 rankings, 1,280 replies and all four intervals.

## What would better page selection buy?

In an [exploratory calculation](diagnosis.md) after the original comparisons, an oracle could select a known source from the first two, five or ten candidates for each question. Reusing only previously successful answer pairs, that would recover 82, 93 or 107 of 145. In Chinese even the top-five oracle covers just 14 of 32 earlier pairs. No oracle is used in the reader. The 65 actual joint successes already exceed the 43-pair ceiling of a perfect writer constrained to the first page of the direct visual matcher. That lower comparison is concentrated in the dictionary. See the [calculation](diagnosis.json).

## Cost on one RTX 4090 D

| Stage | Wall seconds | Peak allocated GiB | Whole-board kJ |
|---|---:|---:|---:|
| Encode both sets | 457.5 | 16.53 | 99.50 |
| Fit projection | 440.1 | 1.54 | 36.27 |
| Prepare and run all searches | 12.4 | 3.27 | 1.85 |
| Restore and write 640 answers | 209.0 | 17.58 | 45.12 |

Stage wall clocks include setup and file checks. Energy is the board-counter difference during the measured device interval. The encoder cache for training and evaluation took 31,103,328,256 bytes. It is private and unnecessary for deployment.

For 112,045 stored page patches the packed payload used **896,360 bytes**, a factor of 128 below the fitted dense float32 table and 2,048 below the standardised direct vectors. This excludes the original pages, the index header, question features, 4,227,296-byte projection state, transient matrices and the shared reader. The synchronised search totals over 640 queries were 1.915 s packed, 1.389 s dense and 2.440 s direct. These single-run measurements describe this implementation and scale. They do not demonstrate a 128-fold speedup or reduction of the language model.
