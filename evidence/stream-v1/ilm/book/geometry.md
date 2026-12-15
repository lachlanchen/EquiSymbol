# A quarter of a local cell is enough

Consider two increasing lists of integer boundaries on the same line. Write $r_A(x)$ for the distance from $x$ to the closest **other** cut of the first list, and similarly for the second. Keep an edge $(x,y)$ if

$$4|x-y| \leq \min(r_A(x),r_B(y)).$$

Both exterior pairs must pass. A measured gap, overlap or failed exterior test excludes the band from training pairs. Inference keeps the ordinary proposals. Vertical reading uses the same test with height as the unit.

### Every surviving match is ordered

If $x<x'$ then the distance between them is at least four times either permitted error. Thus $y'-y$ is at least $(x'-x)/2>0$. Apply this argument in reverse to exclude two matches for a single cut. To enumerate the matches, compare the two next positions. If $x<y$ and the test fails, discard $x$. Any later $y'$ is closer to $y$ than to $x$, making $x$ ineligible for $y'$. The reverse case is symmetric. Each comparison consumes at least one boundary. The [implementation](../../../../radial/ilm/correspondence.py) takes linear time and needs no recognition labels.

### A lower bound on interval overlap

Two accepted pairs delimit intervals with lengths $a,b$. Let $D$ be the sum of the absolute endpoint displacements. Each displacement is at most $\min(a,b)/4$, so $D \leq (a+b)/4$. The intersection and union have lengths $(a+b-D)/2$ and $(a+b+D)/2$. Thus the ratio is at least $3/5$. The intervals $[0,4]$ and $[1,5]$ attain this bound.

With tolerance zero, the retained cuts are exactly the intersection of both cut sets when exterior endpoints agree. Any coarsening of both must have all its boundaries in this intersection. Thus it defines the finest common coarsening, even when a single glyph in one view spans many in the other. A positive tolerance makes more boundaries available at the cost of the measured displacement.

See the [Lean proof](../../../../research/formal/InkPartition.lean), [kernel log](theory.json) and [exhaustive check](../../../../tests/test_ilm_correspondence.py). The check enumerates all 375² pairs of two to four edges drawn from positions 0 through 9 and compares the scan with an independent all-pairs test. The theorem is about a single physical coordinate. It gives no guarantee about another axis, correct line detection, transcription, or which mark a reader should select.
