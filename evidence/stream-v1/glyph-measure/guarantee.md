# When a line keeps its letters

[The kernel run](kernel.json) checked thirteen results in [GlyphMeasure.lean](../../../research/formal/GlyphMeasure.lean) with Lean 4.12. These results connect a learned line count, the optical score and a loss that can be measured on aligned training images. They apply to the real-valued [integration rule](method.md). The neural weights, boundary detection and finite precision code are checked separately.

A scan site occupies an interval in cumulative mass. Cut every such interval at the integers. Summing intersection lengths over the sites gives one for each output slot. Summing over the slots returns the original rescaled site mass. Two positive pieces cannot reverse their order. These properties still hold with empty intervals. They explain why splitting a response between sites need not add a second letter.

## A sufficient condition for retaining a letter

Suppose a line has $n$ marks and total predicted mass $S>0$. If $|S-n|<1/2$, the rounded count is correct. If the error at each cumulative boundary including the end is at most $d$, then rescaling each prediction $p$ by $n/S$ adds at most $d$ to its boundary error. This uses $0\le p\le S$. In particular if the true interval from the start of a letter to its end runs from $j$ to $j+1$, the predicted interval at those two boundaries still contributes at least $1-4d$ to slot $j$. The errors at those boundaries and the total are sufficient. No independence assumption enters the bound.

For one competitor, let the unnormalized score advantage of the correct glyph be at least $m>0$ at sites belonging to the letter and at least $-L$ elsewhere, with $L\ge0$. The advantage after a unit-weight average is positive if $4d(m+L)<m$. Apply this to every competitor. Rescaling a nonzero averaged query to unit norm preserves a strict inner-product comparison. The [decision lemma](../../../research/formal/GlyphMeasure.lean) allows fractional membership and uses a boundary error measured **after** rescaling. For the preceding condition its argument is $2d$.

The sum of squared cumulative errors controls the largest squared boundary error on a particular line. An average over a corpus cannot certify every line. A correct slot count alone cannot certify even one letter. The condition above is sufficient and can be very conservative. It says nothing about a question whose answer requires several separate passages or about marks that a camera never observed.
