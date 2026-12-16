# One decision over a long scan

[Training source statistics](geometry.md) · [Two resolutions](two-resolutions.md) · [Reader](../glyph-context/protocol.md)

### The problem of an answer on a page boundary

A question consumes part of a 960-glyph attention field. A complete document often needs several fields. Two common shortcuts introduce different errors. Nonoverlapping crops can split the one line the user asked about. Voting over overlapping crops gives a location extra chances to win simply because more crops include it.

Retain the positions and word rectangles from the [uncut scan](alignment.md). Write a space between consecutive words, leave an unassigned location for a word without a visible decoding, and keep a pointer to its original image. Let the question have $q$ glyphs, and let $m=960-q$ be the remaining capacity. A candidate answer is any nonempty interval on the document of at most $l=96$ glyphs. Use windows of length $m$ starting at zero and at multiples of $4\lfloor (m-l+1)/4\rfloor$. Stop when the last window reaches the end. The final window may be shorter. Do not clip the question or document. Count a request that cannot be processed as a failure.

The step $d$ is at most $m-l+1$. For an interval beginning at $i$, the last window starting at or before $i$ contains its entire length. If this is the final window the claim follows from reaching the document end. Otherwise its start is at most $d-1$ positions before $i$, so even length $l$ fits. Aligning the steps to four also preserves the phase of the reader's four-glyph groups.

### A single probability on source addresses

Use the fixed-size visual encoder in each window. Let $s_{wa}$ be its unnormalised log score for candidate $a$ seen from window $w$. Let $V_a$ contain the windows that cover **all** of the interval. The global law is

$$
M(a)=\frac{1}{|V_a|}\sum_{w\in V_a}\exp s_{wa},\qquad
P(a)=\frac{M(a)}{\sum_b M(b)}.
$$

The encoder must produce comparable log scores across windows. Subtracting a separate log normalizer in each window would change the task. A constant score places the same mass at every address including across a boundary. If every view gives the same score for an address then adding or removing covering views does not affect that mass. If scores differ, copying only one view can change it. This is a correction for geometric multiplicity, without a guarantee of invariance to context. The same answer string at two different places continues to have two possible witnesses.

For a nonnegative training credit $u(a)$ fixed from the target wording, minimize $-\log\sum_a u(a) P(a)$ whenever some credit is positive. Its derivative at a window score is

$$
\frac{\exp s_{wa}}{\sum_{v\in V_a}\exp s_{va}}\left(P(a)-
\frac{u(a)M(a)}{\sum_b u(b)M(b)}\right).
$$

Thus the gradient requires only two sums over windows of weighted sums over local intervals. At training time subtract $\log |V_a|$ at each valid local position and accumulate the two totals, with and without $u$. This avoids building a document-length by document-length matrix. At prediction time pool contributions at the same full-page address **before** taking a maximum. One local maximum per window is insufficient. Take two views of two intervals with weights $(9,8)$ and $(1,8)$. The largest local weight is 9 but the second interval wins 8 to 5 after pooling.

A public comparison of alternative overlapping-window schemes must use the same information, scoring and cost accounting. The [present benchmark](protocol.md) scores one free response per question and keeps image and question interventions separate. This derivation establishes how to combine views. It does not establish that the learned reader can recognize a mark or answer the question.
