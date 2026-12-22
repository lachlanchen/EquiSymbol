# What a contrast can teach

[Plan](protocol.md) · [Objective](method.md) · [Lean 4.12](../../../research/formal/ParallelVacancy.lean) · [Axioms](proof.json)

A ticket office can name a train and its destination while giving no price. A useful reader should answer one question and decline the other. Suppose the model places positive weight $\exp(a)$ on finding an answer to the first question and unit weight on absence. Use $\exp(b)$ and one for the second. The sites are independent in this model **before** imposing the constraint. Their analogy to physical binding sites concerns normalisation. One observation consists of a question and its page.

## The information that survives matching

With $\sigma(a)=\exp(a)/(1+\exp(a))$, conditional on exactly one answer existing, the probability that it belongs to the first question is

$$
\frac{\sigma(a)(1-\sigma(b))}{\sigma(a)(1-\sigma(b))+(1-\sigma(a))\sigma(b)}
=\frac{\exp(a)}{\exp(a)+\exp(b)}
=\sigma(a-b).
$$

The conditional loss for the first alternative is $\log(1+\exp(b-a))$. For any other logit pair $(c,d)$ the probability is identical **if and only if** there exists one real $t$ with $(c,d)=(a+t,b+t)$. See `condition_on_one` and `exact_content`. An edition, typeface or topic can be neutralised to the extent that it contributes an additive common offset. This calculation gives no guarantee for interactions with individual questions.

This identifies a real limitation of training by comparison alone. Both $(-1,-2)$ and $(2,1)$ yield the same conditional preference. A reader using zero as its support cutoff rejects both questions in the first case and accepts both in the second. We therefore train on individual decisions too. For a candidate interval whose conditional hit logit is $h$, the exact log ratio of a hit to vacancy is $a-\log(1+\exp(-h))$. This is the action used by the new reader. It is valid as a likelihood identity for its estimated probabilities even if those estimates are poor.

## The cost of assuming that two editions agree

For interior probabilities let $R(p,x)=-p\log(x)-(1-p)\log(1-x)$ be the expected conditional log loss, and $D(p,x)=R(p,x)-R(p,p)$. For the population conditional term alone, consider two editions with true probabilities $p,q$ and predictions $x,y$. Define

$$
F(x,y)=R(p,x)+R(q,y)+2(x-y)^2.
$$

Any predictor satisfying $F(x,y)\le F(p,q)$ also satisfies

$$
D(p,x)+D(q,y)+2(x-y)^2\le2(p-q)^2.
$$

The theorem `price_of_agreement` follows by subtraction. Its usefulness requires strict propriety. Applying $\log t\le t-1$ separately to both outcomes proves that each $D$ is nonnegative and vanishes precisely at truth. If $p=q$, the unique minimiser is therefore $x=y=p$ (`aligned_identification`). For different probabilities, the right side quantifies the possible excess conditional log loss. This cannot reconstruct a damaged translation or guarantee improved benchmark answers. The implemented empirical loss also contains individual terms and shares weights across examples. No global optimisation or independence of natural questions is assumed in the evaluation.

The [numerical checks](../../../tests/test_parallel_vacancy.py) cover the three outcome masses, gradients for absence, the paired gradient under shifts, and optical pooling when only part of a run was chosen. Reproduce the 15 declarations with `python -m research.check_stream_theory ParallelVacancy` using the project's mathlib installation.
