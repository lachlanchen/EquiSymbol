# Why the two drawings share an unnormalised key

[Study](protocol.md) · [Lean development](../../../research/formal/PairedLetters.lean) · [Kernel check](proof.json)

The reader has one context. It predicts a point $z$ for the missing expression. A shared eye encodes each word $i$ drawn in two styles as $a_i$ and $b_i$. The prediction and the two individual keys have unit norm on the regular branch of the encoder. Take one inner product against a stored midpoint,

$$
 m_i=\frac{z^\top}{\tau}\frac{a_i+b_i}{2}={u_i+v_i\over2}.
$$

The two unpooled score vectors $u,v$ give two categorical laws $p,q$ on the **same** words. At temperature $\tau=0.05$ the midpoint gives

$$
r_i=\frac{\exp m_i}{\sum_j\exp m_j}
=\frac{\sqrt{p_i q_i}}{A},\qquad A=\sum_j\sqrt{p_jq_j}.
$$

This is classical [logarithmic pooling](https://arxiv.org/abs/2102.07081). In the language of statistical mechanics, the dot products specify negative energies and the denominator is the partition function. The proposed use in our writer is to store the pooled output geometry, to learn it from both views of **each possible answer** on every update, and to recover the desired print afterwards. This need not double the context computation or keep two banks of phrase scores. It still costs an extra encoding of the training targets.

## What is optimal?

Imagine committing to a single predictive law before the missing word is known. Measure its gain on word $i$ relative to the mean log loss of the two separate drawings. With the stored midpoint the gain is

$$
\log r_i-\tfrac12(\log p_i+\log q_i)=-\log A
$$

for **every** $i$. The geometric mean never exceeds the arithmetic mean, so $A\leq1$, strictly when the two laws differ. For any other positive law $s$, mass conservation gives at least one word with $s_i<r_i$. On that word its gain must be smaller. The midpoint law therefore gives the unique best worst-case saving, allowing even competitors that are not representable as inner products. The argument applies to any finite nonempty bank and strictly positive distributions. A law that assigns a word zero probability suffers unbounded loss there.

The results `compile`, `root_factor`, `partition`, `gain`, `strict_benefit` and `unique_maximin` check the route from stored keys to this decision. The vocabulary indices must correspond across both prints. This argument cannot recover a word outside that vocabulary. It excludes the auxiliary mixture with single-character predictions.

## What might break?

1. The guarantee is against the **average** of the two losses on the same question and weights. It need not beat the better head. Two equally plausible but incompatible explanations can leave a third word at the top. The theorem about retaining a shared winner requires a strict advantage over every rival in one view and at least a tie in the other.
2. Normalising again removes information. With $z=(1,0)$, keys $(3/5,\pm4/5)$ yield a midpoint dot product $3/5$. A second word has both keys $(4/5,3/5)$ and yields $4/5$. Projecting the midpoint back to the sphere reverses their order.
3. In finite precision we compare each compiled logit to the explicit arithmetic mean. A uniform error of $\epsilon$ preserves the maximum if the top gap in the **sum** of the original logits exceeds $4\epsilon$. The proof covers arbitrary real perturbations within that bound. The empirical checks measure numerical error for the actual implementation.
4. If the source typeface changes, $z$ can also change. A common bank does not solve reading. That is why we separately measure dependence on the print, accuracy of the final four glyphs and changes of choice when supplied a list.
