# How many missing entries may the eye replace?

The [experiment](design.md) counts a substitution on **either** of two printings as an error for the identity. It measures recognition on the 801 represented identities separately. There is no deliberate corruption or language prompt.

## A counting argument

Condition on the gallery, optics and all paired scores. For a particular cutoff rule let $v_i$ be the stronger of the two scores for missing identity $i$. Write $C$ for the uniform sample of 808 out of 1,456 missing identities. For a cutoff $t$ equal to the $k$th greatest $v_i$ in $C$, fewer than $k$ elements of $C$ lie strictly above $t$. On an actual replacement the score must strictly exceed $t$. This covers additional vetoes such as a tie between gallery entries.

Take a fixed top set $H$ of the $h=m+k-1$ strongest identity scores. Suppose at least $k$ members of $H$ lie in $C$. At most $m-1$ slots in $H$ are then available to the assessment group. A further erroneous replacement would be outside $H$. Every score in $H$ would be at least as high and thus strictly above $t$, contradicting the calibration rank.

Consequently the number of samples allowing at least $m$ false replacements is bounded by

$$ B(m,k) = \sum_{j=0}^{k-1}\binom{h}{j}\binom{1456-h}{808-j}. $$

This counts calibration subsets by their intersection with $H$. Divide by $\binom{1456}{808}$. Any tie ordering fixed before sampling works. The same proof covers more than two views if $v_i$ bounds their scores from above.

| Limit among 648 absent identities | First failure $m$ | Calibration rank $k$ | Top set size $h$ | Probability bound over six rules |
|---|---:|---:|---:|---:|
| 1% | 7 | 1 | 7 | 0.020380 |
| 2% | 13 | 4 | 16 | 0.017569 |
| 5% | 33 | 18 | 50 | 0.009079 |

The sum over all 18 combinations is at most 0.047028. None of the six rules needs to be independent of another. The guarantee is over the single uniform calibration draw on these fixed identities. No sampling guarantee transfers to a new bank, other readers, new printings, another script or the next 648 glyphs in a book.

## What the verification covers

[Seven checked statements](../../../../../research/formal/StreamLostSigns.lean) include the prefix obstruction, a count over finite samples, its application to arbitrary fixed scores with strict acceptance and a simultaneous union bound. [Lean 4.12 recorded the axioms](../../../theory/lost_signs.json). The proof takes an ordered prefix, the rank property and a fixed score function as hypotheses. The combinatorial part does not verify the randomness source, network, or arithmetic of a particular implementation.

The [sampling record](draw.json) uses the equivalent count by prefix positions. The [second calculation](../../../../../research/check_missing_ranks.py) compares all three ratios by exact integer cross-products and reproduces the draw by tracking every candidate identity through the transpositions. The [receipt](bound.json) retains the integer cardinalities. The first calculation also enumerates all 2,026 nontrivial splits of populations of size two through ten, covering 495 choices of size, rank and failure count.

Lastly, two identities can share exactly the same picture. No deterministic function of that picture alone can take two different required actions on it. Keeping the incoming image leaves a later reader free to resolve the ambiguity from the larger passage. This argument gives no assurance that the later reader can resolve it.
