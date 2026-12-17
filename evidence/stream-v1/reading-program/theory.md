# Which readings of a glyph must survive compression?

[Lean source](../../../research/formal/StreamReadingProgram.lean) · [Kernel audit](theory.json) · [Alphabet reduction](../alphabet-attention/) · [Whole-request protocol](protocol.md)

A blurry sign can have many readings. The reader sends a 128-channel average to its language model and records the most likely sign and its probability. Could a later question recover the other probabilities from that information alone?

## Two readings with one visual representation

Let the readings of a sign have probabilities $p_i$ and let $v_i$ be arbitrary fixed $d$-dimensional features. The first moment is $m(p)=\sum_i p_i v_i$. Allow the decoder to be any function of that moment. It may even run separately on every possible query sign.

With more than $d+1$ readings there are two distributions with disjoint supports and the same $m$. The proof takes a nonzero linear dependence between the lifted points $(1,v_i)$. Its positive and negative parts have the same positive sum. Normalizing each part gives the two distributions. Since they are two units apart in $L^1$, any common reconstruction has at least one unit of total absolute error on one of them.

The limit persists when the reader saves the winner and its probability too. Fix any desired winning sign $a$. With more than $d+2$ readings, append an indicator for $a$ before taking the dependence. This forces equal mass on $a$ in both distributions. Mix each distribution with the same two ingredients, putting a quarter of the mass on the original, a quarter on the uniform law and half on $a$. Every entry is now positive. The winner is unique, its identity and confidence agree, and the first moments still agree. Total variation between the two distributions is exactly one quarter. The sum of absolute errors over all queried signs must reach at least a quarter for one of the two inputs.

This is a worst-case bound over possible distributions, including those on small subsets of the visual alphabet. It gives no estimate of how frequently an actual camera would confuse a pair. A bound on the sum over all signs also need not imply a large error on a particular word. The result places no restriction on a decoder that can revisit more information, such as the original image.

## A smaller interface for a specific question

The [optical calculation](../../../equisymbol/alphabet_tiles.py) normalizes across the full alphabet at each position. Alongside the mean and the winning reading, it retains the individual probabilities that the present question uses. A repeated query letter refers back to the same probability. There is no second normalization over the question. For fixed query positions, these coordinates suffice for the [run calculation](../visual-uncertainty/) under its independence assumption. The method need never store all 28,534 probabilities per site for simultaneous use by the language model.

The final two theorems identify the boundary where padding is safe in exact arithmetic. Commuting with every reindexing is equivalent to applying a common function independently to each position. One direction follows by reindexing down to a singleton. For an independent row summary and probability law, selecting the active rows and question columns recovers the same result after padding. The argument allows arbitrary padding values, duplicate letters and a deterministic rule for ties. Contextual attention and image segmentation can use neighbouring rows. The implementation keeps their original dimensions and masks. Device rounding is a separate empirical check.

The [eleven declarations](theory.json) were checked with Lean 4.12.0. Reproduce the audit with the matching mathlib build using `python research/check_stream_theory.py StreamReadingProgram`.
