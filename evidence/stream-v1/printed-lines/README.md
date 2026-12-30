# A printed line can change which paragraph answers a question

A 1,983,104-parameter camera moved the supporting paragraph into the first five results on **19 questions** and moved it out on **four**. The visual index, question reader, answer model, page layout and ink were held fixed. The new camera recognized an entire line before assigning shapes to positions on the page. Searching improved. Writing the answer remains much harder.

## A second set of complete papers

We used the next 44 development papers in the order specified in the [protocol](protocol.md), from the [QASPER study](https://aclanthology.org/2021.naacl-main.365/). The questions had previously been evaluated with publisher fields supplied. This time a model received only page images. The 44 newly rendered papers contributed 425 pages and all 149 questions. Each method saw the same first through last pages. The camera learned from rendered training statements. The inference inputs excluded gold locations, article IDs, answers, native PDF text and character maps. All search and answer records [closed together](seal.json) before any use of the reference locations.

| Input and ranker | First region | First five | Page among five | Exact answer | Same-reference first region and exact answer |
|---|---:|---:|---:|---:|---:|
| Region and Match |14|53|118|10|1|
| Lines and Match |24|68|121|11|2|
| Lines and visual BM25 |17|47|119|11|2|
| Lines and Match with a displaced question |2|29|113|—|—|
| Predict and Match |26|68|121|10|2|

The first-five region count uses five passages, several of which can share a page. The page column instead counts the first five distinct pages in the complete ranking. Visual BM25 and Match use identical camera outputs. Displacement rotates the question within an article and covers 144 questions. All other rows cover 149. Giving each paper equal weight, the change in first-five success with Lines relative to Region was **+7.50 percentage points** (95% paired interval +1.70 to +13.64). Relative to visual BM25 it was +11.90 (+3.30 to +20.81). The lower limit against the displaced question was +15.38. All three comparisons passed. The change in exact answers relative to Region was −1.38 points (−6.82 to +2.03) with equal paper weights, even though the pooled count went up by one. The [tables](result.json) give both weightings and each interval.

We could locate evidence for 136 questions with the registered partial alignment rule. Each counted rectangle had to cover at least half the accepted character centers on a unique page. Missed locations, figure-only evidence and unanswerable questions stay in the denominator. With the older strict audit, only 39 questions had locatable evidence. Lines scored 22 strict first-five hits and Region 16. The comparison on supplied fields yielded 107 hits on the same 149 questions. Differences in boundaries and available evidence preclude attributing that gap to recognition alone.

The earlier 44 papers provide a descriptive replication. With partial alignment, the first-five count rose from 31 to 42 among 148 questions, with locations for 112. Under the [original strict audit](../paper-on-desk/), locations were available for 35 and the corresponding counts were four and eight. These are distinct scoring rules. The first study's four hits remain unchanged.

## How much of a line did the model read?

The [training specification](learning.md) fixed 98,304 strips from training material, 12 passes, a batch of 96 and 12,288 updates. A CTC path can spend several frames on a letter or leave a frame blank. The reader collects runs and carries the original ink boxes alongside its proposal. These coordinates also allow an unfamiliar mark to survive without a name.

On 1,089 eligible ordinary lines from 35 of the 44 new papers, Region made 6,169 edits in 44,481 normalized letters and digits (13.87%). Lines made 108 (0.24%), with 1,040 perfect lines. These are addressable, single-baseline rows. The result does not measure formulas, all scripts, punctuation, omitted columns or every word in a PDF. Fourteen of the 8,499 proposed regions remained unreadable. A separate [recount](check.json) covers 297 questions, 3,564 answer scores and 228 intervals across both sets.

The [Lines fit](lines.json) took 172.0 seconds with 51.9 kJ measured at the board. The [Predict fit](predict.json) added a masked latent objective inspired by [I-JEPA](https://arxiv.org/abs/2301.08243), a moving teacher and 148,224 temporary predictor parameters. It took 313.7 seconds and 94.2 kJ on the same RTX 4090 D. Its first-five difference from Lines was −0.13 points (−2.08 to +1.79). Each deployed camera occupies 7,949,088 bytes. We retained Lines as specified. The [new-set run](lines-new.json) took 146.1 seconds and 13.0 kJ including both search methods, answer generation and evidence handling. These energy readings cover the board alone.

## Mathematical limit of this change

At each frame the 97 outcomes share a regular simplex. For a matrix $H$ with $HH^T=I-\mathbf{1}\mathbf{1}^T/97$, a conventional logit vector $z$ rebuilt from 96 contrasts is exactly $z-\bar z\mathbf{1}$. The shared shift cancels in softmax. Thus every alignment probability, and the sum over all alignments of any given transcript, survives the reparameterization in real arithmetic. The reduction is **one** affine output, 193 learned coefficients at width 192. It does not explain the improvement over Region. A single changed winning frame can also affect the next collapsed symbol. For equal-length paths, the transcript edit distance is at most twice the number of changed frames. The constant is attained, for instance when three identical letters become a letter, a blank and the same letter.

The [Lean proofs](../../../research/formal/LineReading.lean) cover both claims. The [kernel check](kernel.json) and [executable tests](../../../tests/test_line_contrast.py) distinguish the exact identities from roundoff, repeated letters and ties. Neither establishes which visually plausible transcript is factually correct.
