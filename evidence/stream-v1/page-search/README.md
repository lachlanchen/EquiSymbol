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

## Ask the same model about a PDF

We used the [fixed questions and reference pages](pdf_protocol.md) in a **174-page illustrated article**. The search index had access to the raster of every page and the printed question. The full-volume reader got two answers right. Both came from the intended page. Given the six intended pages, the same writer answered all six questions correctly. All twelve answers stopped naturally. Limiting the ranking to those six pages would have placed the intended page first five times. We did not run the writer again on that subset.

| Question topic | Intended page | Page found | Intended rank | Rank of six | Reply after search | Reply with intended page |
|---|---:|---:|---:|---:|---|---|
| Spelling | 11 | 11 | 1 | 1 | [1,193](pdf/found/spelling/answer.png) | [1,193](pdf/given/spelling/answer.png) |
| Order of drawings | 50 | 26 | 2 | 1 | [64](pdf/found/drawings/answer.png) | [12](pdf/given/drawings/answer.png) |
| Seal radicals | 112 | 38 | 99 | 4 | [36](pdf/found/radical/answer.png) | [5](pdf/given/radical/answer.png) |
| Egyptian lemmas | 118 | 118 | 1 | 1 | [64,522](pdf/found/egypt/answer.png) | [64,522](pdf/given/egypt/answer.png) |
| Word origins | 129 | 130 | 2 | 1 | [Manitoba, Celsius](pdf/found/names/answer.png) | [Honduras, Huevos](pdf/given/names/answer.png) |
| Chinese usages | 169 | 9 | 18 | 1 | [6,468](pdf/found/usage/answer.png) | [1,901](pdf/given/usage/answer.png) |

Rank of six restricts the original ordering to the six named pages. All links in the last two columns open the reply glyphs as they were written. The [complete results](pdf.json) preserve the order and scores of all pages, the winning patch connections and the checksums of the original packets and pictures. Downloadable EQG files are next to each PNG. [Read them in the browser](https://lachlan.lazying.art/EquiSymbol/marks.html).

One model reviewer who knew both the questions and the answers inspected the full pages used by both routes. Page 11 has 1,193 in the Joint column of the last row. Page 118 says 64,522 training words in its opening paragraph. The other four selections do not substantiate the requested counts or headwords.

- Page 26 compares the order of drawings on a different set of 128 characters. The 64 pages in the question are the denominator. Page 50 gives 12 successful pairs.
- Page 38 shows a change of a resistor value and a question about 林. The 36 in its caption counts marks. Page 112 reports five complete meanings, three plus two.
- Manitoba and Celsius are examples from the following page. The heading and two broken sentence edits on page 129 are about Honduras and Huevos.
- The figure on page 9 concerns locating words in photographs. Its 6,468 counts training examples. Page 169 reports 1,901 headwords with multiple senses.

The questions were written with access to this article before fitting the index. These six demonstrations are too few to measure transfer to technical books. A page can contain convincing evidence for a different question.

[![Search and answer in the local reader](pdf/reply.png)](pdf/reply.png)

[Inspect the selected patch on the question and the original table](pdf/search.png). Shading shows the nearest patch for one part of the question. It cannot establish the cause of the generated answer.

### Deployment check

A separate checkout contained 487 files (383,730,179 bytes), plus the shared 8B checkpoint and runtime. Building the page index took 14.08 seconds. It used 687,648 bytes for patch codes and 34,270 for the header, excluding the PDF and running model. Launching the first command through its complete answer took 85.02 seconds. With the index already present, the five fresh processes took 30.50–35.01 seconds apiece. The browser reused the index. For the first question, all 174 scores, the page raster, patch matches, complete downloaded glyph stream and stop matched the command line. We checked inversion of all twelve reply sheets and closure of the server.

An initial browser replay timed out trying to change the writer while the Options panel was closed. We kept its six command-line runs. After [opening the panel](https://github.com/lachlanchen/EquiSymbol/commit/ed486f74) the full check ran again under the same conditions. All six reply packets, source images and score arrays matched the first attempt. The first log’s SHA-256 was `cedc568161186f7beef0a719e09614215d251f57a0f0b1cda22f4da1ab9d598f`.
