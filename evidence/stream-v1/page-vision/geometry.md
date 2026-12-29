# What the 96-coordinate code protects

The [optical learner](../../../equisymbol/document_eye/full_vision.py) has one continuous prediction at a site. Can a fixed set of directions carry the label without fitting another 7,900 vectors? Here is what follows from the geometry before training. The [ten Lean results](../../../research/formal/PageVision.lean) have a [separate kernel report](kernel.json).

Write an address with four base-13 digits. Use these as coefficients of a polynomial of degree at most three over the field with 13 elements. Evaluate at eight distinct places. Two different messages can agree at no more than three, since each common value gives a root of their nonzero difference. Restricting the alphabet from $13^4$ to the 7,900 optical directions preserves this bound.

Choose thirteen unit vectors pointing from the centre of a regular simplex to its vertices in twelve dimensions. Distinct vertices have inner product $-1/12$. Use eight orthogonal copies with length divided by $\sqrt{8}$. Thus each block contributes $12/96$ on agreement and $-1/96$ otherwise. If $j$ blocks agree, the inner product of the two words is

$$\langle x,y\rangle=(13j-8)/96.$$

The squared distance between different directions is at least $65/48$. This construction guarantees equal energy and bounds the angles. It leaves more than one pairwise distance in the alphabet. Starting from zero unnormalized scores gives equal probability to all directions independently of these distances.

## Recovery and its limit

Suppose the learned prediction is $z$ and we compare it to an intended direction $x$. If each reported dot product has absolute error at most $\varepsilon$, the condition

$$\lVert z-x\rVert^2 + 2\varepsilon < 65/192$$

excludes every wrong maximizer, including a tie. A rival $y$ attaining as high a reported score would satisfy $\lVert z-y\rVert^2\le\lVert z-x\rVert^2+4\varepsilon$. Adding the two squared distances gives at least half the squared separation of the pair. An unrestricted prediction at the midpoint of a closest pair ties at the boundary with zero arithmetic error. A positive temperature and a positive logit scale preserve the maximizing direction under exact evaluation.

For **unit** predictions the more useful angular condition is $\langle z,x\rangle>0$ and $\langle z,x\rangle^2>127/192$. If two directions reached that correlation with $z$, their sum would be too short to have the required projection on $z$. The kernel proves the result by summing the squared coordinates of $2\langle z,x\rangle z-x-y$.

Lean proves the root, similarity, distance, stability and cone implications. It assumes a realization of the stated Gram matrix for the vector statements. The [numerical check](../../../research/page_vision/preflight.py) compares all 28,560 nonzero polynomial differences against the zero word under the actual finite-precision construction and checks the norms separately. It is not a floating-point proof. A confidently wrong reading can still land directly on a code vector. The theorem leaves the two empirical questions open. How often does the image fall near the right vector, and does a better transcription change a whole answer?
