# The same spatial preference in two readings

[Experiment](protocol.md) · [Formal statements](../../../research/formal/ConditionalInk.lean) · [Lean 4.12 replay](proof.json)

A photo shows a large logo on the front of a food packet and a small label on the side. A question about ingredients and a drawing of a short answer both supply weak evidence for the small label. The logo is a plausible target even before either input. Should a combined reader multiply the two posterior maps? That would include the tendency to pick the logo twice.

## Subtraction in a shared field

Fix the picture. Let $I$ be the target site, $A$ the observation of the question, and $B$ the observation of the displayed reply. Write $P(i,a,b)>0$ for their joint law on three finite sets. The observations may be compressed or noisy. They need not have identical units, alphabets or sizes. Let $P(i)$ denote the location distribution given the picture alone. The product approximation preserves both one-cue marginals,

$$
Q(i,a,b)=\frac{P(i,a)P(i,b)}{P(i)}.
$$

Summing over $b$ gives $P(i,a)$, and summing over $a$ gives $P(i,b)$. The posterior $Q(i\mid a,b)$ results from adding the two single-observation logits and subtracting the image-only logit, followed by one normalisation. Constants shared across sites disappear. With conditionally independent observations given $i$, this is the exact posterior. This is the classical [classifier combination problem](https://machine-learning.martinsewell.com/ensembles/Kittler1998.pdf).

There is an equivalent free-energy calculation. In units of thermal energy an equilibrium weight is proportional to $\exp(-E)$. Write the reference energy $E_0$ for the photo alone. Separate perturbations $E_A-E_0$ and $E_B-E_0$ give a joint energy $E_A+E_B-E_0$ if they add. The interaction below measures the correction to this additive model in log weights. This analogy fixes the sign of the reference term. A learned visual map does not imply that the photograph is a chemical system.

## The price of dependence

The writer already saw the question. A conditional independence assumption is especially questionable here. The price in expected log loss has an exact expression in nats,

$$
\begin{split}
\mathbb E_{P(a,b)}
 D_{\mathrm{KL}}\big(P(I\mid a,b)\,\Vert\,Q(I\mid a,b)\big)
  &= I_P(A;B\mid I)-D_{\mathrm{KL}}(P_{AB}\Vert Q_{AB})\\
  &\in [0,I_P(A;B\mid I)].
\end{split}
$$

To see this, split $\log(P/Q)$ into the log ratio of the two conditional location laws and the log ratio of the observation marginals. Average over the original law. The left side of this decomposition before splitting is conditional mutual information by the definition of $Q$. Thus some dependence between readings may affect how often the combination appears without hurting the conditional prediction. The excess can still be large. The formal results are **Scene.preserve_left**, **preserve_right**, **posterior**, **independent**, **identity**, **unavoidable** and **cost_bound**.

The derivation assumes strictly positive cells. For example, an exact transcript which deterministically specifies the second observation need not meet this assumption. The theorem does not bound the actual error of a pair of trained networks by itself.

## Can a correlation change the selected crop?

For a particular pair of observations the interaction is

$$
 d_i=\log\frac{P(i,a,b)P(i)}{P(i,a)P(i,b)}.
$$

Even with exact individual maps, a site $i$ beats competitor $j$ under the true distribution only if its corrected logit gap exceeds $d_j-d_i$. In the formal **Scene.margin** result, add three one-sided errors to this threshold. Charge overestimation of the two log odds in favour of $i$ and underestimation of the original location odds in favour of $i$. Under a gap larger than these four terms, the learned field orders these two sites correctly. We do not know the true joint probabilities of the study photographs.

A different test is directly observable on a fitted model. Let $r$ be the sum of the two learned logit fields. Let $u$ be the shared blank field. A reader may subtract a fraction $t\in[0,1]$ of $u$ and the final score at each site may change by at most $\rho_i$. For a candidate $w$, both inequalities

$$
 r_w-r_j > \rho_w+\rho_j,\qquad
 (r_w-u_w)-(r_j-u_j) > \rho_w+\rho_j
$$

for every competitor $j$ are **necessary and sufficient** for it to be the unique winner throughout the entire range of corrections and allowed perturbations. The worst additive perturbation lowers the winner and raises its rival. The remaining gap is affine in $t$ and attains its minimum at an endpoint. The Lean theorem **sharp** quantifies over all perturbation functions and all real correction fractions in this interval, including ties at the boundaries.

At equal radii the smaller of the two endpoint margins, halved, is the supremal tolerable radius when the same strict winner occurs at both endpoints. If that test fails at zero, there is no such stable selection. We will count these agreements and report the radius on the actual recorded grids. The result certifies stability of a decision. It cannot establish the meaning of a printed phrase or the correctness of the chosen location.
