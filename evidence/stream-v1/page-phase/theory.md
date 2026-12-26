# When does a line have an unambiguous next neighbour?

Take the centre of a glyph, its successor a distance $x$ to the right and a competitor a distance $y$ below. Permit independent coordinate errors of at most $r$ for each centre, including the common anchor. Let $x,r\ge 0$ and $y\ge 2r$. For a nearest-centre rule the horizontal successor wins strictly for **every** placement in these boxes if and only if

$$
(y-x-4r)(x+y)>4r^2 .
$$

The horizontal squared distance is at most $(x+2r)^2+(2r)^2$. The vertical one is at least $(y-2r)^2$. These extrema occur simultaneously. Move the anchor and the other two points by $(-r,r)$, $(r,-r)$ and $(-r,-r)$, respectively. This proves necessity as well as sufficiency. Translation of the page leaves the criterion unchanged. Changing its pitch can cross the boundary.

At 32 by 32 the distances tie even at zero error. At 32 by 40 horizontal selection survives all one-pixel errors. It can fail with two-pixel errors. This explains testing eight rows of extra space at a line break, separately from translating the whole page across encoder patches. The guarantee applies to these centre spacings. White gaps, missing cells, blank lines and punctuation can change actual local geometry. The vision transformer can also read a different direction from that suggested by geometric proximity.

[Lean derivation](../../../research/formal/PagePhase.lean) · [Kernel check of all eight results](proof.json) · [Design and limits](protocol.md)
