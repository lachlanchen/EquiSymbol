# Training an index of page pairs

[Population and tests](protocol.md) · [Visual measurements](../../../equisymbol/evidence_runs.cpp) · [Network](../../../equisymbol/evidence_pair.py)

The released documents have between two and ten articles. Of 90,447 training sets, 262 have only two articles. The source rule excludes these from learning. On development, 21 out of 7,405 have only two articles. Keep them in the denominator. The number of candidates comes from the list of article headings. No model output, validation answer, supporting label or difficulty class was used to set the rules below.

## Comparing pictures

Form local classes of identical 32 by 32 grey images. Drop all-white images inside each field for the index only. Neither case folding nor a character lookup enters the statistic. A match of width $w$ covers a query position when some substring of exactly $w$ marks containing the position appears in the field. Take the union over occurrences. Hashes locate candidates and comparing every mark establishes equality. No run crosses a field boundary. Use widths 1, 2, 3, 4, 6, 9, 13 and 20. Repeating an observation with a different font can change the result.

For each question mark let $T$, $B$ and $M=T\cup B$ be the sets of documents with matches in their titles, bodies or either. For each mark in heading $i$ let $Q$ indicate a match in the question, $U$ be the set of matching **other** titles, $V$ all matching bodies and $W$ matching bodies other than its own. All measurements below are means over positions in the stated field. A fraction is zero if its numerator does not apply, its denominator is zero or its field is empty.

* The first six individual channels average membership of $i$ in $T,B,M$, membership in $T$ weighted by $1/|T|$, membership in $M$ weighted by $1/|M|$, and $M=\{i\}$ over the question.
* The remaining six average $Q$, membership of $i$ in $V$, nonempty $U$, nonempty $W$, nonempty $W$ outside $Q$ and the union of $Q$ and nonempty $W$ over heading $i$.
* For a directed edge from $i$ to $j$, average membership of $j$ in $U$, membership in $W$, membership in $W$ outside $Q$, membership in $W$ weighted by $1/|W|$, membership in $U\cup W$ and membership in $W$ inside $Q$ over heading $i$.
* Over the question average both titles, title $i$ and body $j$, both documents, $M=\{i,j\}$, title $i$ without document $j$, and document $i$ without document $j$ weighted by $1/|M|$. The first three are intersections of position masks.

Each of the eight widths contributes twelve individual and twelve directed values. A [separate enumeration](../../../tests/test_evidence_runs.py) uses sets of tuples. A test constructs two bundles on four distinct marks. The articles form the cycles A–B–C–D–A and A–C–B–D–A, each heading pointing to the next heading with a single image in its body. A question containing only A gives identical individual features for every article in both bundles, yet the page linked from A changes. This ambiguity is a limitation of these individual measurements. The edge array resolves it. The test concerns information available to the network, without evidence that training learns to use it.

## Predictions

An MLP with widths 96, 40 and 24 and two GELU activations encodes a document. Concatenate the two individual embeddings in the specified order with the 96 edge channels. Map the resulting 144 inputs to widths 48, 24 and 1 with GELU after the first two layers. Average the two directional logits before taking a softmax over unordered pairs. Never include the diagonal or padding. Resolve exact ties by the lexicographically first pair of original ordinal positions. The network contains 13,025 learned scalars. Its predictions over unordered pairs commute with a permutation of input documents up to floating point rounding. Resolving an exact tie by position need not commute.

Linked uses all measurements. Individual shares the construction and training procedure and always supplies zero edge channels. Coverage ranks individual pages by the sum over widths of half the third plus half the fifth individual channel. Select the largest summed pair. This baseline has no probabilistic interpretation.

## Fixed optimization

Compute the training statistics once. Check the first 64 bundles against the direct 32 by 32 pixel API and verify their anonymous renumberings. Bind the data, both registration files, code and feature arrays before starting either fit. Take the same initial state and the same 24 passes in Individual and Linked, in that order. Shuffle whole questions using PCG64 with seed 603001, independently permuting the training set for each pass. Use PyTorch seed 603001, batches of 256 with the final partial batch kept, FP32, AdamW with betas 0.9 and 0.98, decay 0.02 and global norm clipping at 1. Minimize the negative log probability of the complete training pair. Use 5% linear warmup followed by cosine decay from 0.002 to 0.0001 over all steps. Use only the terminal state and record the two likelihood traces. No development observation chooses a step or an arm. Retain the index fitted without answer wording even if the final benchmark fails.

One core with a 10 GiB limit and zero swap for the training feature pass. For network training use one RTX 4090 D, one host core, at most 20 GiB host memory and 19 GiB allocated device memory, zero swap, with no other learner from this project active. Limit each operation to 90 minutes. Abort a failed data or finite-value check. The original validation projection contains only questions and documents. Compute no validation statistics for model selection.
