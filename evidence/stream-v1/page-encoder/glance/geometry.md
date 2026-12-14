# Where can a changed mark travel?

The reader sends four pictures to a common attention position. Sharing weights between passes reduces the number of learned parameters. Moving the boundaries between passes also gives adjacent marks a way to meet within a position, even if another position receives little attention.

Number the real cells from zero. In a pass with left padding $s$, the two coordinates of cell $i$ are

$$ B_s(i)=\lfloor (i+s)/4 \rfloor,\qquad R_s(i)=(i+s)\bmod 4. $$

The exact inverse on these coordinates is $4 B_s(i)+R_s(i)-s$. Masking the unused coordinates after each pass prevents a boundary from passing padding into a new group as content.

Consider a route through three successive groups, allowing free interaction inside a group. Ignore the extra communication between groups from attention and the short skip. For offsets $(0,s,0)$ a route from $i$ to $j$ requires real intermediate positions $u,v$ with $B_0(i)=B_0(u)$, $B_s(u)=B_s(v)$ and $B_0(v)=B_0(j)$. With fixed boundaries the endpoints must share a group. With a two-cell shift, such a route exists **exactly when the original group numbers differ by at most one**. For adjacent groups one can take the positions immediately to the left and right of their common boundary. Both exist even in a truncated last group. This proves connectivity of a particular path. Whether the weights use it is an empirical issue. Both readers have global attention.

## Numerical stability of the selected image

Let $a$ denote the reference scores on the legal spans and $b$ a second evaluation on the same spans. Suppose $l\le b_i-a_i\le h$ for every span. If the largest reference score exceeds the runner-up by more than $h-l$, its location must remain the unique maximum. The winner can shift by $l$ while a competitor shifts by $h$, so equality can produce a tie. A common offset imposes no penalty. This can be tighter than twice the largest absolute discrepancy.

The [replay](../../../../research/verify_stream_glance.py) widens the two binary32 grids to binary64, bounds the extrema and spread outwards, and bounds the winner's gap downwards. A single legal answer needs no test. The calculation assumes ordinary correctly rounded IEEE subtraction. It uses observed numerical differences on the given page. It gives no guarantee on another input or compiler, and it says nothing about the correctness of the reference answer. Address and pixel comparisons run independently, including every uncertified case.

The [Lean proofs](../../../../research/formal/StreamGlance.lean) have a [kernel audit](../../theory/glance.json). The [finite checks](../../../../tests/test_glance_geometry.py) include each supported width, exact dyadic arithmetic, ties and common offsets.
