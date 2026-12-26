# Discounting pages that match almost any question

When the reader searched 128 Chinese pages, it sent 62 of 256 questions to the same page. We fitted a correction from other question pictures. It reduced the busiest page's share to 36 questions. Across all three collections, the reader found 13 more pages on both questions and gave **both correct answers on five more pages**.

[Registered comparison](protocol.md) · [Eight mathematical results](theory.md) · [Learned backgrounds](../../../models/glyph-stream/page-centering/centres.safetensors) · [Reader](../../../equisymbol/visual_dialogue/page_centering.py) · [Grades](result.json) · [Independent recount](recount.json)

## A penalty computed once per page

Each question patch votes by its best match on a page. For each page we measure the same score against a bank of unrelated training patches. We subtract a fraction of that score when ranking pages for a new question. The model chooses a background by the mean feature of the current question alone. It does not use other test questions, their owners or the source of the correct answer. It retains the actual top-matching locations of the **selected** page.

From the original [5,632 training pages](../page-search/fit.json) we set 192 pages per library aside to choose the fractions. Each of the remaining 10,112 questions contributed four visual patches. We retained 128 cluster means per library and their populations. On the 576 calibration pages the best of the 729 registered combinations raised the number found by both questions from 401 to 406. The fitted fractions were zero for English passages, one half for Chinese passages and one quarter for dictionary entries.

## Two questions about the same page

| Source | Pages | Raw | Dense | Unit | Full | Fitted | Before | Joint | Given |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 128 | 42 | 37 | 46 | 42 | 42 | 28 | 28 | 68 |
| Chinese | 128 | 25 | 35 | 37 | 36 | 34 | 6 | 9 | 32 |
| Entries | 64 | 42 | 34 | 36 | 46 | 46 | 31 | 33 | 45 |
| All | 320 | 109 | 106 | 119 | 124 | 122 | 65 | 70 | 145 |

Raw uses the previous eight-byte code. Dense retains all probabilities. Unit subtracts the full compressed background. Full scores all sampled patches individually at the fitted fractions. Fitted uses the same fractions with compressed backgrounds. These five columns require the correct page on both questions. Before and Joint require the correct page and exact answers on both questions before and after adjustment. Given supplies the source to the same Ink writer. We did not generate answers for Unit or Full.

**Retrieval** gained 4.06 percentage points in the pooled comparison (95% interval 2.19 to 6.25) and 7.03 in Chinese (3.13 to 11.72). The fitted adjustment improved 13 pairs and lost none against Raw. Its difference from Unit was 0.94 points (−2.81 to 4.69). Against Full, one pair improved and three were lost. Of 640 individual choices, 611 agreed with Full and the margin inequality certified agreement for 481.

**Retrieval and answers together** gained 1.56 points (0.31 to 3.13). The three additional Chinese pairs and two additional dictionary pairs account for all five gains. We resampled source pages 10,000 times within each library, retaining both questions. The English and Chinese passage results remained below half the corresponding Given counts (28 of 68 and 9 of 32). The original reader therefore remains the default. The earlier errors motivated this comparison on the same development collections. Fresh confirmation remains open.

## How much depends on the writing batch?

The [new generation](write.json) used all 640 questions. The selected page stayed the same on 576. On those prompts 18 action traces and ten output packets differed between runs. One extra exact answer came from such a case. The [sensitivity check](unchanged.json) holds the first grade fixed on every unchanged input. Then the count requiring the right answer and source on single questions rose from 221 to 229 instead of 230. All 320 paired success indicators agreed with the original comparison. The [sensitivity calculation](../../../research/page_centering/unchanged.py) reads only hashes and the private grade ledger.

## Cost and reproducibility

The [training file](fit.json) records 91.85 seconds to fit the backgrounds, including reading the saved projections. The fitted state occupies 398,920 bytes. The [index](rank.json) adds 7,680 bytes to 896,360 bytes of page codes, three 64-bit scores per page. The 12.27-second ranking comparison includes every control and the numerical checks. Answer generation took 170.93 seconds, 40.77 kJ of whole-board energy and 17.58 GiB peak allocated memory on one RTX 4090 D. A smaller index by itself gives no guarantee of faster answers.

The [stored output closure](sealed.json) covers all pages, questions, page choices and the raw returned glyphs. The [second implementation](../../../research/page_centering/recount.py) recomputed all 16 intervals. The reader accepts the same soft question patches and packed pages as [the earlier projection](../page-search/). Compute `offsets = center.index(pages)` once for each unchanged ordered volume. Then use `center.select(query, pages, offsets).adjusted`. The score denominator is carried with the selection. A different volume needs fresh offsets even when its page count is unchanged.
