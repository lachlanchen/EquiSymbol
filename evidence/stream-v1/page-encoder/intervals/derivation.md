# Which parts of the evidence can move a boundary?

A reading position inside the candidate has two ways to object. It can carry weak evidence that it belongs in the answer, or strong evidence that the endpoints should lie at other distances. The [method](protocol.md) uses both. Three properties separate this rule from matching two endpoint images.

## Direction and cost

For a quotation of width $d+1$ beginning at $s$, let $l(i,k)$ include the membership score and the left log probability and let $r(i,k)$ contain the right log probability. Their sum over positions equals

$$
 \sum_{j=0}^d l(s+j,j) + \sum_{k=0}^d r(s+d-k,k).
$$

Reversing the second index gives the positionwise definition. The left scan is indexed by $s$, the right scan by $s+d$. A prefix sum at the correct endpoint reads out each interval. The two scans cost $O(TW)$ for passage length $T$ and maximum width $W$. Explicitly summing over every candidate's contents would cost $O(TW^2)$ for $T\ge W$. The [implementation](../../../../radial/stream_interval_votes.py) restricts the separate training loss to the supplied locations. Its sparse gather uses $O(KW)$ space for $K$ acceptable locations. This is a bound on the new scoring operation. Attention, training, image measurement and writing the response add costs.

## How much evidence does a position carry?

Let $a$ be the probability of choosing a particular position by first drawing a uniformly random acceptable location and then a position in it. Let $b$ be its probability under uniform sampling from the passage. In the binary loss both distributions contribute one unit. At that position the function $a\log p + b\log(1-p)$ is uniquely maximized at $p=a/(a+b)$ when $a,b>0$. Its optimal log odds are $\log a-\log b$. When $a=0$ and $b>0$, the supremum occurs as $p$ tends to zero. For repeated answers this accounts for each occurrence and for the lengths of all acceptable intervals containing a given mark.

A common additive offset in the local scores shifts every quotation's **mean** by exactly that offset, even across different lengths. The maximum and tie set stay fixed. Under summation this invariance would be lost. Consequently a fitted global membership bias has no direct effect on the chosen answer, although it affects the binary loss.

## When does interior evidence correct a mistake?

Call the endpoint logits of a correct interval and one rival $A$ and $B$. Suppose each position of the correct interval has support at least $a-e_i$, while in the rival support is at most $b+f_i$. Use the means $\bar e,\bar f$ on the two respective intervals. If the absolute error in each final logit is bounded by $\epsilon$, the correct interval wins this comparison whenever

$$
 (a-\bar e)-(b+\bar f)>2(B-A)+4\epsilon.
$$

The inequality must hold for every wrong candidate to certify the answer. Each candidate gets its own offset probabilities even on a shared glyph. This sufficient condition does not establish how often training will yield the required local evidence. A confidently mislocated interior can also move a correct endpoint answer away from its source.

The [Lean development](../../../../research/formal/StreamIntervalVotes.lean) proves the reversal, strict binary optimum, log odds, invariance, averaging bound and pairwise margin over real numbers. The [kernel record](../../theory/interval_votes.json) lists the assumptions. [Numerical tests](../../../../tests/test_stream_interval_votes.py) compare the value and gradient with a separate enumeration for widths 1, 3, 7 and 96, cover padding and ragged targets, and check recovery of the unmodified endpoint calculation including the dropout stream.
