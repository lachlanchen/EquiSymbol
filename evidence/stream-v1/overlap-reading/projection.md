# Recovering a global interval distribution from local readings

Let $S_i$ contain the legal answer intervals visible in window $i$, and let $p_i$ be the reader's positive softmax on this set. Two occurrences of the same word at different positions are different events. A shared event has the same physical start and end in both views. A start in the overlap does not suffice.

Write $d=N-192$ and $s=960-q-192$. On long pages $d>s\ge512$ and $K=\lceil d/s\rceil\ge2$. Each stride is between $\lfloor d/K\rfloor\ge256$ and $s$. Thus no three windows intersect. An answer of width at most 96 fits either in the field where its start first occurs or in the next field, since the common strip is 192 marks wide.

## Projection

We seek one distribution $R$ on the union that minimizes

$$\sum_i D_{\rm KL}(p_i\ \|\ R(\cdot\mid S_i)).$$

Split each window into its exclusive intervals and at most two shared strips. On $C_i=S_i\cap S_{i+1}$ write $a=p_i(C_i)$ and $b=p_{i+1}(C_i)$. Both are positive. Set $s_0=1$, $s_{i+1}=s_i a/b$. Give exclusive intervals weight $s_i p_i(x)$. Give each shared interval the single weight

$$s_i a\frac{p_i(x)+p_{i+1}(x)}{a+b}.$$

Its total over the strip is $s_i a=s_{i+1} b$, so the mass of the whole window is $s_i$. Normalize the union once. Within each shared strip the two new conditional probabilities sum to the two original probabilities. Outside the strips the conditional probability is unchanged. The constructed conditionals $r_i$ thus match both row totals and each column total $\sum_i p_i(x)$.

For any positive alternative $Q$, the log of its conditional probability at $x$ has the form $u(x)-v(i)$. The same is true of $R$. The expectation of a function of this form depends only on those two margins. Consequently

$$\sum_i [D(p_i\|Q_i)-D(p_i\|r_i)]=\sum_i D(r_i\|Q_i)\ge0.$$

Equality requires every conditional distribution to agree, and the connected chain then fixes all relative window masses. An alternative with zero mass on an observed event has infinite loss or an undefined conditional. When the observations already come from a common global distribution, the projection recovers it exactly. A constant change to all logits of any one window cancels. Raw averaging does not have this invariance.

## Where the argument stops

The theorem concerns conditional scores. Improving agreement with the reader does not guarantee better answers. Unreliable estimates of tiny shared masses can accumulate substantial errors in the global log scales. Every adjacent strip changes the log scale by $\log a-\log b$. If each of the two log masses has absolute error at most $\delta$, the log scale at distance $k$ can drift by as much as $2k\delta$.

The [Lean file](../../../research/formal/StreamOverlap.lean) verifies the margin certificate and local identities over real numbers. Coverage of this particular layout and the construction of all its margins follow from the argument above. [Tests](../../../research/overlap_reading/test_overlap.py) check the actual coverage masks, normalization, shared ties, legal scores far below floating-point exponentiation range, and the gradient of the objective. The implementation compares log weights in binary64. The exact theorem does not certify floating-point tie decisions.
