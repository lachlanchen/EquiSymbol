# Two uncertain pictures can agree without a transcription

[Study](protocol.md) · [Reader](../../../equisymbol/printed_pairs.py) · [Overlap calculation](../../../equisymbol/printed_pairs.cpp) · [Finite tests](../../../tests/test_printed_pairs.py)

A dark mark might plausibly stand for either of two letters. Seeing that letter twice in a photograph is ambiguous in a second way. Two adjacent matches of a short word may share ink. Counting the windows then overstates the probability that at least one match exists.

## The quantity shared by the two streams

Fix a window of length $k$ beginning at $i$ in one picture. Draw each identity independently, conditional on all detected positions. Use $X$ for the resulting word. Let $N$ count windows in the other picture equal to $X$. For camera laws $p_t,q_t$, linearity of expectation gives

$$
D = \mathbb E N = \sum_j \prod_{s=0}^{k-1} \langle p_{i+s},q_{j+s}\rangle .
$$

This identity holds even when different possible occurrences overlap. Within a given comparison all positions on each side are distinct, and the two pictures are sampled independently. Reversing the two roles uses the transpose of the same inner product matrix. Language features use $\Pr(N>0)$ at the two edges of each window.

Let $S$ be any set of candidate strings for $X$, let $p(x)=\Pr(X=x)$, and let $a_x$ and $c_x$ denote respectively the probability of any occurrence and the expected number of occurrences of $x$ in the other image. Write $L=\sum_{x\in S}p(x)a_x$. Then

$$
L\leq\Pr(N>0)\leq
L+\min\left\{1-\sum_{x\in S}p(x),\quad D-\sum_{x\in S}p(x)c_x\right\}.
$$

Indeed, the omitted event requires $X$ to lie outside $S$, and its indicator is bounded by the omitted count. The midpoint minimizes the worst absolute deviation over this interval. If two shapes cannot agree then $D=0$ and the width is zero even when the omitted probability mass is large. At the opposite extreme, when the first word is certain, including it in $S$ gives width zero regardless of the uncertainty on the other side.

## Computing the selected terms

Keep the four most probable patterns for every start and every length $1,2,4,8,16$. Combine two retained lists by multiplying weights and keeping the largest four products. An omitted half has four alternatives of at least its mass. Pairing each with the same other half supplies four products of at least the omitted product. Thus the list is sufficient to attain the four highest probabilities, with any order allowed among equal probabilities. Ties can give different bounds. The inequality holds for all such choices. Doubling the length uses sixteen candidates per start, independent of alphabet size.

For one retained pattern $x$, write $F_j$ for the probability that the first match starts at $j$ and $U_j=1-\sum_{h<j}F_h$. Write $b_j$ for the product of matching probabilities at that window. Index starts at zero. Then

$$
F_j=b_j U_{\max(0,j-k+1)}
-\sum_{d=1}^{\min(j,k-1)} \mathbf{1}\{x_{0:k-d}=x_{d:k}\}
 F_{j-d} \prod_{s=k-d}^{k-1}q_{j+s}(x_s).
$$

The first term excludes starts ending before this window. Their exclusion is independent of the symbols starting at $j$. Among the remaining events, earlier first starts overlapping this window are disjoint. An overlap requires the shared letters to agree and the remaining $d$ letters to match independently. Subtraction gives the recurrence. Summing $F_j$ yields $a_x$, and summing $b_j$ gives $c_x$. See the background on [string overlap](https://www.sciencedirect.com/science/article/pii/0097316581900054).

The camera produces contextual observations, so independent site draws are a modelling assumption. The computer uses binary32 probabilities and inner products, with binary64 recurrence and clamping at probability boundaries. These are numerical estimates of the analytic brackets. The finite tests enumerate strings on both sides, including repeated symbols, an omitted match at a tie and deterministic overlapping patterns. The analysis concerns shared shapes alone. It leaves learned attention, reading order, segmentation errors and final answer accuracy to experiment.

The [Lean results](../../../research/formal/TwoImpressions.lean) cover the two bounds from conditional probabilities and counts, the finite sum exchange, the midpoint, exactness at a zero remainder and the necessary overlap condition. The [kernel check](axioms.json) concerns these eight statements. The numerical implementation is checked separately.
