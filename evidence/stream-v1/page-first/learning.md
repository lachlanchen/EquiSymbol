# Learning what to keep before the question arrives

[Design](protocol.md) · [Lean source](../../../research/formal/PageFirst.lean) · [Kernel audit](axioms.json)

Two questions about the same paragraph may demand quite different answers. It would be a mistake to ask an early, question-independent encoder to reproduce both sets of teacher states exactly. This experiment gives that encoder a precise target and moves the part it cannot predict to the question-dependent layers.

## When a reading can be reused

Write $P$ for the set of visible passage addresses in local coordinates. Consider a masked attention operation at $i\in P$. Each term in its numerator and denominator depends only on the states at $i$ and some $j\in P$. If two inputs agree at all passage addresses, both sums agree. The same holds for every output coordinate and any subsequent local function of those values. The [first three results](../../../research/formal/PageFirst.lean) formalize the scalar attention reduction, composition of any list of layers preserving this property and equality under an arbitrary subsequent reader that only needs this restriction of the early states.

The restriction has operational consequences. A passage offset that counts earlier question marks can reveal question length. Agreement with a particular question can change a site's visual features even under a perfect attention mask. The early encoder must use only within-side positions and observations. Its answer head may use the full match information later. A new edit to the passage changes an input to the encoder and invalidates the corresponding language memory.

The layer result assumes a fixed set of local passage addresses after reindexing. It does not certify a particular GPU kernel or its padding and rounding.

## Two questions about one page

Let $a$ and $b$ be the two vectors from the frozen instructor at the same visual run. A stored prediction $p$ is made before either question arrives. With squared error,

$$
\frac{\|p-a\|^2+\|p-b\|^2}{2}
=\left\|p-\frac{a+b}{2}\right\|^2+
 \left\|\frac{a-b}{2}\right\|^2 .
$$

The second term is an irreducible error for a single predicted vector on this pair. The unique optimum is their mean. This is an empirical pair identity. It need not be the expectation over all questions one might ask. A model with limited capacity may miss even this optimum.

Write $m=(a+b)/2$, $d=(a-b)/2$. For late predictions $u,v$, define

$$
R=\frac{\|u-d\|^2+\|v+d\|^2}{2}
=\left\|\frac{u-v}{2}-d\right\|^2+\left\|\frac{u+v}{2}\right\|^2.
$$

The loss trains the change between the two requests and charges any spurious common component predicted late. The error of the reconstructed representations $p+u,p+v$ averages to

$$
\|p-m\|^2 + R + \langle p-m,u+v\rangle
\ \leq\ 2(\|p-m\|^2+R).
$$

The cross term matters. Only when it vanishes can the two errors simply be added. The training objective controls the reconstruction error without a hard constraint on predicted innovations. The identities and the bound hold in each coordinate and therefore after summation. Neither teacher nor predictor is needed for answering a question after training.

Finally, in a two-question, two-answer comparison, common row and column scores cancel. Each correct assignment needs a positive difference between the two total scores. A store can preserve a plausible name on the page without conveying **which** question it answers. For this reason we require free answers to both questions, even when the supplied pairing is easy.

## Reproduction

With Lean 4.12 and the mathlib revision in the audit available, run

```bash
python -m research.check_stream_theory --lean /path/to/lean \
  --mathlib-project /path/to/ilm_theory --output /tmp/page-first.json PageFirst
```
