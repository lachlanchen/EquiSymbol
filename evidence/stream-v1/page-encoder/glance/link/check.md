# Identifying a mark across prints

The [source reservation](reservation.json) contains 124 English and 176 Chinese article families, each chosen before prediction. The same 300 originals give 600 same-print or independent-print requests, with 176 additional changes of character form. They are repeated measures. Of 56,262 English passage cells, 47,023 receive changed pictures. The rest include spaces, 171 shaped clusters of several characters and three unsupported cells. Of 35,016 Chinese cells, 34,589 receive changed pictures. The partial change of character form affects 6,550 positions over all 176 Chinese texts. Several spellings already shared pixels before reprinting.

## What is learned

The [fixed program](training.json) has 4,194,304 pictures. A batch contains all 94 visible ASCII types and 162 other classes sampled without replacement. Draw two members independently, including the possibility of different forms in the same class. Draw one of ten [training prints](../../../reading-layer/sources.json) or the original typed image for each, with independent optical variation for the prints. Across the program there are 53,428 comparisons between different members of the same form pair. The [exposure counts](exposure.json) address the old training alphabet and the 2,574 admitted reciprocal pairs. The program includes all eligible nonspace characters. Blank cells keep their exact correspondence.

Scale the 16 by 16 footprint to Euclidean norm eight, apply a 64-unit SiLU layer and a 64-unit linear layer, and normalize the output direction. Minimize the mean of row and column cross-entropies of the 256 by 256 similarity matrix after division by temperature, with the diagonal as target. Use full-precision AdamW at weight decay 0.01, clip gradient norm at one, warm up linearly to 0.003 over 256 steps and decay to 0.0001 by a cosine over the remaining steps. Only the final state can enter evaluation.

## What the correspondence can guarantee

With threshold $t$ and positive margin $d$, a pair can be added only if its score is at least $t$ and exceeds all other candidates in its row and column by at least $d$. Empty rows admit no pair. An already matched mark remains reserved. Two different destinations for the same source would each need to beat the other by $d$. This proves one-to-one correspondence on added links. It also places a real limit on recovery when a passage uses two forms of one letter missing from the question's exact matches.

If every similarity changes by at most $e$, a link admitted at $t+e,d+2e$ will remain admissible at $t,d$, holding the candidates and exact matches fixed. A sufficient condition for complete recovery is that uncovered target links are one-to-one and eligible, score at least $t$, and every other edge has score below $t$ and at most $t-d$. The classifier may violate this sufficient condition.

A length-$2k$ shared diagonal exists if and only if the two consecutive length-$k$ diagonals exist at the corresponding positions. Applying this recurrence four times and projecting onto the two axes gives all ten flags. Adding valid or erroneous links can only add flags. Correctly recovering the comparison relation recovers these flags even when the pictures changed. It need not recover the final selection because the page network still sees the different ink.

[Theorems](../../../../../research/formal/StreamLink.lean) · [Lean audit](../../../theory/link.json) · [Training](../../../../../research/train_stream_link.py) · [Deployment](../../../../../radial/stream_print_link.py)

## Checks

Verify addresses, endpoints, every original rectangle and all score arrays before reading the gold keys. Recount run flags by direct diagonal comparisons using the original cell hashes. Measure mark links on all position pairs. Count the number of question types with more than one distinct unmatched passage type of the same source spelling. Report address accuracy, accidental visual collisions, and exact selection of any altered Chinese answer separately. The source material stays local.

For serving, compare the single-core CPU kernels on all 776 requests at batch one, one warm-up followed by three alternated passes. Time the full visual path from the two anonymous streams through materialized return pictures. Break out the time for correspondence. No cache of observations or answers. Replay one real example per language and print at the public command line. Require complete agreement in addresses and pixels with the same arm before attributing its reading result to this path.
