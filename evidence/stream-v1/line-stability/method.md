# Why the nearest different reading is local

A blank and a printed mark can exchange first place without changing a word. For example, if the best path reads two identical marks and nothing else, replacing either one by a blank leaves the same transcription. Replacing both erases the word. The least costly change of the answer can therefore use two adjacent frames. It never needs three.

## What the margin measures

Fix the finite real-valued log scores of every address at every frame, after any branching probabilities have been added in log space. Include the ordinary blank. Let $a_i$ be the first maximum and let $d_i(x)$ be its score minus the score of address $x$. Write $C$ for the greedy collapse operation that merges adjacent repetitions before dropping blanks. Define

$$
D=\min_{y:C(y)\ne C(a)}\max_i d_i(y_i).
$$

A budget $u$ admits all addresses whose local costs are at most $u$. The allowed paths form a Cartesian product. Every path for $u<D$ gives the same transcription. At $D$ at least one path gives a different transcription. For real scores with independent coordinate changes bounded by $r$, a change in winner requires a gap at most $2r$. Conversely for $2r>D$ one can raise each desired address on a witness path by $r$ and lower every competitor by $r$. Thus $D/2$ is the infimum score perturbation in the maximum norm that changes the reading. Boundary ties depend on the decoder. Shared neural parameters and pixel transformations need not realize these score changes.

## The local test

Treat the initial previous address and the virtual successor of the final address as blank. An observed frame writes its own address precisely when it differs from the preceding address and is nonblank.

Suppose every allowed replacement in any one or two adjacent frames of the best path leaves the transcript unchanged. Consider any allowed path. Restore its first frame to the best address while keeping its second frame. This can affect only what the first and second frames write. Compare the two paths that keep this same pair of alternatives but have the best suffix. They give equal transcripts by hypothesis. The suffix sees the same predecessor in both paths, so its contribution cancels on the right. We can therefore restore the first frame with any allowed suffix. Continue from the restored address. Induction proves invariance of the whole string. The converse follows because these adjacent replacements are themselves allowed paths.

Consequently the minimum over adjacent changes is exact. For each window, compare the emissions at the two sites **and the first unchanged site after them** with their previous emissions. Omitting the third emission could miss the merging of repeated letters. Retain the least expensive differing window.

## Five choices suffice

At a single site any address different from the blank, preceding address, current address and successor necessarily inserts a mark missing from the old local emissions. If the budget admits five choices, at least one of those five makes such a change. Otherwise the five highest scoring labels contain every eligible choice. So the same test on at most 25 pairs per position gives the exact threshold. The initial winner must be retained even if many scores tie. With the lists available, the search takes linear time in the number of frames.

The [Lean file](../../../research/formal/LineStability.lean) proves the adjacent-window equivalence, the existence of a witness, the foreign-address argument, the five-choice cardinality step and the two score inequalities. The [kernel audit](kernel.json) lists its proof dependencies. The [code](../../../equisymbol/line_stability.py) uses binary64 score differences. Its isolated verification applies a different procedure to the full stored scores. Starting from a blank predecessor and zero letters emitted, retain every reachable pair of predecessor and prefix length at strictly smaller costs. Check each new emission against the next address in the reference transcript, and check every terminal length. Replay the reported witness at its reported cost. The proof concerns exact abstract comparisons. The observation concerns the actual numerical scores.

This says nothing about where on a page a letter is cut. Equal readings may have different bounding boxes. An unknown character can also carry different ink at the same unknown address. The witness is evidence about the decoder only.
