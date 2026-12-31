# A stability radius for a visual answer

The reader can say **5** by counting, reading a 5, or adding 2 to 3. Preserving the total probability of the result can leave its explanation free to change. A second distinction matters for negative answers. The system compares the **best** answer's probability to a multiple of the probability of silence. It can decline even when the total probability of returning something is near one.

[Derivation in Lean](../../../research/formal/RetainedActions.lean) · [Eight checked statements](kernel.json) · [Algorithm](../../../equisymbol/decision_radius.py) · [Tests](../../../tests/test_decision_radius.py) · [Measurement plan](stability.md)

## The teaching signal

Let $P$ be the earlier distribution and $Q$ the student's, on the same legal actions, including refusal. Use natural logarithms. The observation fixes the valid windows, the starts each owns and the permitted numerical addresses. Discard impossible branches. For one branch with masses $x,u$ and local laws $p,q$,

$$\sum_i xp_i\log\frac{xp_i}{uq_i}=x\log\frac{x}{u}+x\sum_i p_i\log\frac{p_i}{q_i}.$$

Applying this identity successively at acceptance, operation, window and address gives the [training penalty](../../../research/retained_actions/loss.py). The weights on descendant losses come from the original distribution. This avoids building an array of all joint paths. It also makes the conditional penalty on a rarely used operation small.

A printed quotation keeps its physical address. For each numerical value, sum the masses of the paths that return that value. The log-sum inequality on each class gives $D(P_\mathrm{class}\Vert Q_\mathrm{class})\le D(P\Vert Q)$. Equality is attainable. Within each class, distribute its new mass in proportion to its original path masses. The conditional laws inside that class are then unchanged.

## The closest competing forecast

Use the pooled law on a fixed page and question. Let a class of mass $x$ win against a rival of mass $y$. A positive class has multiplier 1 and refusal has multiplier $\exp(c)$ for the [chosen script cutoff](../../../equisymbol/responsive_page.py). Let $r$ be the rival's multiplier divided by the incumbent's, so $x\ge ry$. To make a tie, hold the other class masses fixed and put

$$v_*=\frac{x+y}{1+r},\qquad u_*=r v_*.$$

The least forward relative entropy that lets this rival meet or beat the incumbent is

$$B(x,y,r)=x\log\frac{x}{u_*}+y\log\frac{y}{v_*}.$$

To see why, write $d(x,u)=u-x+x\log(x/u)$. This is nonnegative. Summed over normalized masses it gives relative entropy. At the tie point the two tangent terms sum to

$$\frac{(x-ry)(rv-u)}{(1+r)v_*}\ge 0$$

for all alternatives with $u\le rv$. Dropping all other nonnegative terms gives the lower bound. The tie attains it. A strict reversal can approach the same cost arbitrarily closely by moving a little mass from $u_*$ to $v_*$. Take the minimum over all rivals. A strict budget below that radius preserves the decision irrespective of the tie rule. At equality the tie rule matters. The smallest cost can come from a different rival than the second highest weighted score.

## What the bound covers

The radius is exact over positive class distributions with fixed costs. A particular family of neural networks need not reach the tie. On fixed observations and a fixed script, either the full or the pooled divergence being smaller than the radius suffices. A change to the script can reverse the comparison with **zero** divergence. For example, refusal of mass 0.2 loses to a single answer of mass 0.8 at multiplier 2 and wins at multiplier 6. We exclude changed scripts from guarantees even if they happen to preserve the output.

A class certificate protects the answer's numerical value or a quotation's address. The numerical witness may still move to a different place. Equal words printed twice can have separate addresses. A different input changes the legal support itself. An unchanging answer can also be wrong. The finite real arithmetic proofs do not certify the rounded operations of a particular implementation.
