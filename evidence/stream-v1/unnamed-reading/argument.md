# What the terminal alphabet can lose

The model exposes two images of an answer. The first is cut from the unaltered sheet. The second reflects its proposed reading. A recognized letter can be drawn in the ordinary face. An unrecognized mark can be kept in the second image at its original resolution. Each proposed position can also be projected into a stream of 128 signs. The geometry of the code tolerates perturbations, but the entire register has only **one** direction for an unknown shape. This imposes a limit even with perfect transmission.

Let $p:I\to S$ take answer addresses to positions in the page. Let $x_s^g$ be the proposed page with picture $g$ at site $s$. For two distinct pictures $g,h$,

$$
x_s^g\circ p\ne x_s^h\circ p
\quad\Longleftrightarrow\quad
s\in p(I).
$$

This formula requires a common returned address. Selection may change when the model sees a new shape. Changing an unselected site may *cause* such a move. When both runs keep the same address, equal codes for $g$ and $h$ imply equality of the full code streams. If the address contains $s$, decoding that common stream cannot recreate both proposed images, even given $p$.

For a more general bound let the observed packet and target picture of two reruns be $(c,x)$ and $(d,y)$. Give a single decoder access only to the packet. If it assigns mass $q(x\mid c)$ to an exact restoration, then

$$
\mathbf{1}\{c=d,\ x\ne y\}
\le (1-q(x\mid c)) + (1-q(y\mid d)).
$$

For equal packets and different pictures the two point masses sum to at most one. Otherwise the bound follows from nonnegativity of errors. With $K$ such collisions among $N$ attempted pairs, the expected failure fraction over the $2N$ calls is at least $K/(2N)$. A failed emission contributes zero to $K$ and cannot reduce this bound. It need not be assigned a fictitious visible answer.

The [Lean proof](../../../research/formal/UnnamedReading.lean) treats an arbitrary placement and an arbitrary conditional law satisfying those two mass bounds. [Kernel check](kernel.json). The experimental check stores the exact image dimensions and RGBA bytes with the packed signs. In particular, it checks the substitution at its selected offset even if another mark looks identical. Equality after projection is tested on the complete packet. One additional channel carrying just the missing shape at every unknown site is sufficient when the known palette is lossless. This argument neither rates semantic accuracy nor proves minimality of a storage scheme.
