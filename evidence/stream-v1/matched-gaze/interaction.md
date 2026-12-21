# What can two observations per question establish?

[Exchange design](protocol.md) · [Lean proof](../../../research/formal/MatchedGaze.lean) · [Checker record](proof.json)

Fix a page with $n$ questions. The reader assigns question $i$ the region $v_i$. The same region may occur for several questions. Call the number of occurrences of region $c$ its multiplicity $m_c$. We identify regions by the rectangle in the original page. Let $S_{ic}$ be a score of the reply to $i$ given the overview and rectangle $c$. This is a table of possible measurements. We generally observe only two cells per row. Each answer is produced freely.

Let $\pi$ permute the questions on the page. We measure

$$
D=\sum_i(S_{i,v_i}-S_{i,v_{\pi(i)}}).
$$

For every vector $a$ of question effects and $b$ of region effects, $D(S-a-b)=D(S)$. The row terms cancel within each answer pair. The column terms cancel because the same regions occur the same number of times. This includes poor legibility that affects every question equally. It also includes the quality of one part of the page that is useful equally for all questions. [Goyal and colleagues](https://arxiv.org/abs/1612.00837) paired a question with two similar images whose answers differ. Here the full image, question and reference answers stay fixed. We exchange only the region given a second look.

## A lower bound on the interaction

Use $U_{ic}=[c=v_i]-[c=v_{\pi(i)}]$. Let $V$ be the sum of the reciprocals of the multiplicities of both regions over rows where they differ,

$$
 V=\sum_{i:v_i\ne v_{\pi(i)}} (1/m_{v_i}+1/m_{v_{\pi(i)}}).
$$

The unobserved table must satisfy, for every additive explanation,

$$
D^2 \le V \sum_{i,c} m_c (S_{ic}-a_i-b_c)^2 .
$$

Indeed $D$ is the inner product of $U/\sqrt m$ with $\sqrt m(S-a-b)$. The first squared norm is exactly $V$. Each repeated crop contributes at most two in total, irrespective of its frequency. Treating identical views as different columns would discard this improvement. The constant is sharp. With $a=b=0$ the table $U/m$ gives equality. An overall shift by one half and a small common scale put it inside the unit interval while preserving equality with the corresponding shift in $a$. This statement is about real scores. A given reader and a discrete marking rule may not attain the extremum.

If $V>0$, report $|D|/(n\sqrt V)$. This bounds from below the root mean square departure from additivity under **independent** uniform draws of a question and a donor on the page. If $V=0$ report zero. Combine pages by weighting each **squared** bound by its question count, dividing by the total and taking the square root. Compute this separately for ANLS and exact answers and for each reader. A nonzero bound concerns the score and includes the scorer's own comparison with a question-specific reference. It does not identify the internal mechanism that produced a score.

## Scale of the intervention

If a circular order of the $n>1$ questions is chosen uniformly, each possible different donor follows $i$ in the same number of orders, by renaming the other questions. Write $x=S_{i,v_i}$ and $y=\sum_{j\ne i} S_{i,v_j}$. Then

$$
\frac{n-1}{n}\left(x-\frac{y}{n-1}\right)=x-\frac{x+y}{n}.
$$

The unscaled difference tests a forced change of donor. The scaled difference estimates the effect relative to an independent draw, which could pick the same donor. A singleton contributes zero. The actual order is fixed by the published ranking. The proofs cover cancellation, this scalar identity and the norm bound, without assuming that any hash provides randomness. We do not infer a zero interaction from a zero difference.
