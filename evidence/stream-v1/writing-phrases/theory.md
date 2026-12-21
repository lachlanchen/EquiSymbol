# When can a reader write an expression it has never seen?

[Design](protocol.md) · [Lean source](../../../research/formal/OpenPhrase.lean) · [Kernel report](proof.json)

Suppose a reader sees a space for four marks. It can recognise a familiar expression, or choose a mark for each of the four places. Both routes can leave exactly the same marks on the page. Judging either route in isolation can change the answer.

Let $p_j$ be the distribution at place $j$ and $P(x)=\prod_j p_j(x_j)$ the free distribution on strips. Write $q_i$ for the mass assigned to entry $i$ and $f(i)$ for its ink. Sum the probabilities of all entries which leave the same ink, $Q(x)=\sum_{i:f(i)=x}q_i$. The conditional probability $\rho$ that the reader uses a familiar entry can depend on the question. The probability of what we see is

$$M(x)=\rho Q(x)+(1-\rho)P(x).$$

For a finite alphabet and any finite set of positions, this has total mass one. An unresolved optical cell counts as one possible output and gets no credit as a correct visible cell. The calculation accommodates different addresses with identical output. Probabilities add only at identical outputs.

## A small exact search

Choose a mode $m_j$ at each place. Their concatenation $m$ maximises $P$. Outside the illustrated collection $M(x)=(1-\rho)P(x)\le M(m)$. It therefore suffices to score **the collection and one more strip**, even if $m$ itself is in the collection. This finds a global mode. Retaining every tie can require many more outputs. Any winning strip outside the collection must be a mode of $P$ when $\rho<1$. The check of every illustrated entry matters. On three outcomes, the distributions $(.55,.05,.40)$ and $(.05,.55,.40)$ have different modes. With equal weights they give $(.30,.30,.40)$. Taking only their two favourite answers omits the unique winner.

## The price of writing a new phrase

When $Q(m)=0$, for every illustrated strip $x$ with positive $Q(x)$ let $\Delta_x=P(m)-P(x)$. The reader can return $m$ as a maximiser if and only if

$$\rho\ \le\ \min_{x:Q(x)>0}\frac{\Delta_x}{Q(x)+\Delta_x}.$$

A tie with a known phrase under the product makes the bound zero. Concentration of the illustrated distribution or uncertainty about just one mark can greatly reduce the allowable weight. This is a measurable constraint on novelty even for a perfectly normalised output layer. It is possible for a nominally open reader never to profit from its free path.

The two contributions act like competing binding states at equilibrium. Conditional on a particular output, their shares are $a/(a+b)$ and $b/(a+b)$ with $a=\rho Q(x)$ and $b=(1-\rho)P(x)$. When both are positive, the log odds of the first state are $\log a-\log b$. In dimensionless free-energy units this is the difference between the two negative log weights, with the sign favouring the lower cost. This analogy supplies an exact responsibility calculation. It implies no claim about the physiology of reading.

## What the proof covers

The [15 declarations](proof.json) check pooling, non-negativity, normalisation, exact decoding, the novelty threshold, the three-way example and posterior odds in real arithmetic. The threshold follows from the pointwise comparison in `critical_weight` over all active entries and `shortlist`. Floating-point comparisons, rendering, transfer to a new text and the accuracy of the learned probabilities need separate experiments.
