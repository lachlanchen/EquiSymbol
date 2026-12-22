# A visual answer need not have a unique address

[Study design](protocol.md) · [Lean proof](../../../research/formal/AcceptedInk.lean) · [Kernel report](proof.json) · [Earlier decision problem](../surface-decision/theory.md)

## What should a site predict?

Suppose one question and photograph give a reader a finite number of possible crops. The unknown annotation $G$ can give credit to many of them, or none. Let $Y_i(G)$ be the indicator of success for site $i$, allowing arbitrary dependence among the indicators. A reference action $0$ is always worth $b$, where $0<b\le1$. In the experiment $b=1/2$. Marginal success $p_i=E[Y_i\mid X]$ is conditional on the **information actually supplied to the prediction head**. In particular $p_0=b$. Put $T=\sum_i p_i$.

Consider a distribution $q$ on these actions and the loss

$$
 L(q,G)=-b\log q_0-\sum_{i\ne0}Y_i(G)\log q_i.
$$

Do not divide by the number of solutions on this example. This applies the [pick-all-labels reduction](https://proceedings.neurips.cc/paper/2019/file/da647c549dde572c2c5edc4f5bef039c-Paper.pdf) to the physical task with a reference action of fixed value. [Calibrated label ranking](https://ke-tud.github.io/~juffi/publications/ecai-06.pdf) adds a virtual comparison label. [Prior work on choosing just one positive label](https://arxiv.org/abs/1810.11671) already demonstrates a potential inconsistency. Our question is what can be recovered from a common spatial normalisation when the set of accepted locations changes with the depicted word.

The conditional expectation is $-\sum_i p_i\log q_i$. Its unique minimum over the closed simplex is $q^*_i=p_i/T$. At that minimum **every** success probability is recoverable by $p_i=bq^*_i/q^*_0$, regardless of overlap. The largest mass selects a Bayes action. Compare only the crops to force a return. Compare the crops to the reference to allow a decline. With logits $s_i$ measured relative to zero for the reference, the predicted success is $b\exp(s_i)$, clipped at one, and the option to decline has a fixed threshold. Zero probabilities can occur at the population minimum. With finite logits these are limiting cases.

There is a physical way to arrive at the parametrisation. At equilibrium several states can compete for [a common vacant site](https://sites.engineering.ucsb.edu/~jbraw/chemreacfun/CHEMREACFUN-book-2nd-edition-5th-printing.pdf#page=283). A shared denominator changes the individual occupancies. Their ratio to the empty occupancy gives the corresponding activity ratio, unaffected by competing states. Here that reference is an available action at every location count. We also learn from the surrounding image responses before applying a shared normalisation, drawing on the idea of [divisive normalisation in vision](https://www.nature.com/articles/nrn3136). These are design motivations. The probability claim follows from the payoff and the loss.

## How much decision error can remain?

Set $x_i=Tq_i$ and $d(p,x)=x-p+p\log(p/x)$ in nats, with $d(0,x)=x$. A positive $p$ requires a positive $x$ for finite cost. The conditional excess over the optimal loss is $D=\sum_i d(p_i,x_i)$. Every summand is nonnegative and vanishes exactly at equality. See **average**, **difference**, **strict**, **unique**, **optimal**, **floor**, **reference** and **binding** in the formal development.

If $p_i\ge p_j$ and $q_j\ge q_i$, then

$$
 (p_i-p_j)^2\le 2(p_i+p_j)\bigl[d(p_i,x_i)+d(p_j,x_j)\bigr]\le4D.
$$

This applies to the best and selected actions, with or without the reference. No factor counting locations is needed. For any $u$ the scalar log inequality gives $d(p,x)\ge pu-x(\exp u-1)$. Apply it at $t-t^2/2$ and $-t-t^2/2$ respectively, for $t\ge0$. The two exponentials sum to at most two by $\cosh t\le\exp(t^2/2)$, and the second is at most one. The forecast ordering makes the sum of the two terms involving $x$ nonnegative. Maximise $(p_i-p_j)t-(p_i+p_j)t^2/2$ to obtain the result, with zero total handled separately. The key steps are **support**, **mgf**, **choice_bound**, **pair_regret** and **risk**.

The exact least charge for this one reversed order, allowing a tie, is $d(p_i,m)+d(p_j,m)$ with $m=(p_i+p_j)/2$. Subtract this from the observed pair charge. What remains is $d(m,x_i)+d(m,x_j)+(p_i-p_j)\log(x_j/x_i)/2$ for positive $m$. Matching both forecasts to $m$ and all other forecasts to their targets attains equality and preserves total mass. This addresses a single comparison. More restrictions on the selected action can increase the required cost. See **exact_charge** and **attainable**.

## How one change of scale can reverse the answer

Show a reader two disjoint words. Suppose the first is wanted with probability $m/(m+1)$ and the other with probability $1/(m+1)$ for an integer $m>1$. Exactly $2m$ proposals show the first word and one proposal shows the second. These are genuine overlapping success sets, realised by repeating the first rectangle. The first word is better than declining, which in turn is better than the second.

Divide the training loss on each example by $1/2+\sum_{i\ne0}Y_i$. In the optimal distribution the mass per proposal for the first word is now $A=m/[(m+1)(2m+1/2)]$. For the second it is $B=1/[(m+1)(1+1/2)]$. The reference receives $(A+B)/2$. Now $A<(A+B)/2<B$, so even with the option to decline the reader returns the rarer word. The lost success probability $1-2/(m+1)$ approaches one. The 6,400-site limit still allows $m=3199$. See **payoffs**, **flipped** and **near_one**. This is a worst-case construction, with no claim about the frequency of such photographs.

The bound concerns excess over the unknown conditional optimum. Training loss, an ensemble of highly correlated rectangles or a calibrated sample mean does not establish that excess. The experiments independently record actual hit rates, calibration errors and the cost of declining.
