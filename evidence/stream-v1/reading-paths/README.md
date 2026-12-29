# Reading a dictionary entry by its shape

The most reliable place to find a printed name is a stretch of marks in the same order. A sum over short matching runs found the page of **182 of 288** new dictionary entries. The adjacent-pair score found 72 and the ranker trained on Web photographs found none. Combining the new score with a 2B page encoder raised the count to **234** with typed questions and **224** from pictures. The same change was not useful throughout a reading system.

## What was tested

The nine books and all 5,657 indexed pages were familiar. We reserved 96 English headwords and distinct printed addresses in each of three dictionaries, excluding the earlier headings and question pages. All three pools filled. We also drew eight new interior pages in each of the nine books before writing a short question per page. An assessor inspected the first selected heading per dictionary and every question page. The questions are authored and the books are local copies. This measures new requests on familiar material. It cannot establish independence from the pretraining of either external model.

The [protocol](protocol.md), [roster](roster.json) and [question commitment](questions.json) precede ranking and writing. The [derivation](derivation.md) gives the normalized sum over possible starts, lengths and skips. At matched sites, the method weighs coincident optical directions inversely by their frequency. It allows uncertainty on both sides and gaps of one mark. No spelling list or text layer enters that calculation. A second implementation walked the paths in reverse. All 5,312 winning pages across the four optical rules agreed, with a maximum finite score difference below 2.85 × 10⁻¹⁴ bits. See the [independent replay](parity.json) and [Lean check](kernel.json).

## Where the page was found

The first two columns give correct top-one and top-five results within the named dictionary. The next column searches the entire nine-book library. For natural questions we give the first page and the joint endpoint within the named book. Joint success requires both the page and a complete correct answer. The last column tests the earlier 512 Web photographs. A dash means that no answer was requested.

| Method | Entry /288 | Top five /288 | All books /288 | Question page /72 | Joint /72 | Web /512 |
|---|---:|---:|---:|---:|---:|---:|
| Learned Web score | 0 | 0 | 10 | 31 | 29 | 485 |
| Single marks and adjacent pairs | 72 | 148 | 38 | 32 | 31 | 474 |
| Single sites only | 3 | 21 | 0 | 24 | — | 365 |
| Consecutive runs without skips | 142 | 225 | 58 | 18 | — | 394 |
| Runs using the most likely directions | 147 | 246 | 72 | 29 | — | 425 |
| Optical runs | 182 | 268 | 77 | 29 | 28 | 426 |
| Pictured query to 2B | 154 | 248 | 98 | 54 | 52 | 420 |
| Typed query to 2B | 192 | 265 | 122 | 57 | 55 | 482 |
| Optical and pictured 2B | 224 | 277 | 116 | 54 | 52 | 455 |
| Optical and typed 2B | 234 | 284 | 140 | 57 | 55 | 478 |

Optical runs found 57 of 96 Ayto headings, 49 of 96 Jin affixes and 76 of 96 Jin roots. Against the adjacent-pair rule there were 130 wins and 20 losses. The paired 95% interval for the difference was 31.25 to 45.14 percentage points. Against the Web score it was 57.99 to 68.40 points. Typed fusion improved on the typed 2B score by 49 wins against seven losses (10.07 to 19.44 points). Pictured fusion improved on the pictured 2B score by 73 wins against three losses (19.10 to 29.51 points). Both combinations also beat optical runs alone. These are individual bootstrap intervals from 10,000 resamples within books.

## Finding a page and answering from it

One fixed 8B Ink writer answered 69 questions on the indicated pages and six on the next pages in the same books. Optical runs earned 10 of 32 joint successes on the English group and 18 of 40 on the Chinese group. Six more answers were correct despite selecting a different page. Searching all books together gave 22 joint successes. The within-book difference in joint credit against the learned score ranged from −12.50 to 9.72 points and against adjacent pairs from −15.28 to 6.94. The combinations with 2B broke even with their respective encoder on this endpoint. Five gains and five losses for typed queries and seven each for pictures gave the same totals on different questions. A missing page and an incorrect answer require different remedies.

This supports an entry lookup option for these dictionaries. It does not support replacing the photographic reader, which lost 59 first pages on balance (−14.65 to −8.40 points). Nor does it support using the new rule as a general question ranker.

## Cost and checks

The new index added 4,516,232 bytes to 97,437,332 bytes in the measured directory. The median optical stage took 276 ms on one host thread per new heading, across all books, with all four optical variants computed. The 2B comparison uses separate cached embeddings and GPU inference. Its weights and page indexing cost must be included when deploying a combined method. See [query encoding](vectors.json), [ranking](rank.json) and the [encoder study](../reading-shelf/).

The writer made 321 distinct requests for 720 condition addresses. Its final Python equality assertion failed after both output files were complete because JSON converts coordinate tuples to arrays. The [recovery](../../../research/reading_paths/close.py) retained the original nonzero exit, log digest and both archives. It reopened all 209 distinct pages from the original books and verified 963 files and 1,634 decisions before the score join. No answers were regenerated. The median call was 1.82 s. A separate restore or energy measurement is unavailable for this run. See the [writer record](write.json), [full aggregates](result.json) and [independent check](check.json) of 21,440 ranks, 720 requested replies and 137 intervals. Book pages and individual replies remain private.
