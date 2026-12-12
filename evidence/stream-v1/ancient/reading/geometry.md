# What can be replaced without training again?

A table entry represents a family of examples, for instance several forms of one printed type. Each example contributes a unit descriptor. Let $s$ be their sum and let $y$ be the single unit key to store. The training classifier has no role in the following minimization.

If $s=cx$ with $\|x\|=1$ and $c>0$, the total squared error $L$ obeys

$$L(y)-L(x)=c\|x-y\|^2.$$

Expand each squared distance. The terms that depend on the example alone cancel, as do the unit norms of the two candidate keys. What remains is $2s^\top(x-y)$, giving the identity. Thus the normalized mean uniquely minimizes this loss. If $s=0$, every key is tied. The [implementation](../../../../radial/stream_typebank.py) rejects entries with sum norm below $10^{-6}$. The identity quantifies the price of compressing each family to a single direction for this objective. A handwritten family with several distinct clusters can still give poor recognition.

For fixed query features, maximizing the dot product over unit rows is equivalent to minimizing squared distance. If the original scores are $s_i$ and a bijection $\pi$ moves every picture family to a new row, the new scores are $s_{\pi^{-1}(i)}$. The entire set of winning rows moves by $\pi$. A unique winning row carries the same visual content to the receiver when the output table is permuted the same way. Selecting the first index in a tie can break that last conclusion. The physical test records ties separately.

With approximate scores $a_i$ and certified absolute errors $r_i$, the test $a_i-r_i>\max_{j\ne i}(a_j+r_j)$ is sufficient to preserve the winner. It says nothing about whether that winner is a correct transcription. The current index stores float32 rows. No accuracy claim depends on an unverified rounding bound.

[Lean source](../../../../research/formal/StreamExamples.lean) · [Standalone replay with axiom list](../../theory/examples.json) · [Training and held-identity design](plan.md).
