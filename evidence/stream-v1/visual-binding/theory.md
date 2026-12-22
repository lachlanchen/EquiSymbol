# What to change when a reader confuses two kinds of title

[Experiment](protocol.md) · [Lean source](../../../research/formal/VisualBinding.lean) · [24 checked statements](proof.json)

A question can contain one name written as a single character and many spans of Latin letters. If the reader mistakes a word in the question for the subject, a better font match on the same span cannot help. The decision depends on how much mass belongs to each family and how concentrated that mass is at a particular address.

### Which part of a distribution must move?

Condition on the legal intervals of **one** question, with positive mass $p_{ki}$ on interval $i$ of class $k$. Drop empty classes. Suppose a second measurement specifies positive masses $r_k$ summing to one. Keep odds fixed within each class. The resulting probability of writing the title at $i$ is

$$q_{ki} = r_k\,p_{ki}/P_k,\qquad P_k=\sum_i p_{ki}.$$

This is [Jeffrey conditioning](https://www.cs.cornell.edu/info/people/halpern/papers/uai02.pdf#page=20). It does not require pretending that two networks looking at the same image see independent evidence. The class totals are explicit constraints. They may be wrong.

For any positive target law $u$ with class masses $U$, the exact reduction in expected log loss is

$$D(u\Vert p)-D(u\Vert q)=\sum_k U_k\log(r_k/P_k).$$

For an individual target it is simply the log ratio of class weights. If $U=r$ the reduction is strictly positive unless $P=r$. Conversely, targeting an incorrect class can reduce accuracy even if the correct address remains the favourite within its class. When $u$ has the specified totals, the identity also gives

$$D(u\Vert p)=D(u\Vert q)+D(q\Vert p).$$

The last equation and strict positivity of the first divergence on the right for $u\ne q$ prove uniqueness of the least disruptive probability change, as measured by divergence to the original. Multiplying the old weights by $r$ instead would leave class totals proportional to $r_kP_k$.

### When can a new total change the answer?

Let $j_k$ be any highest-scoring address in a class. The effective number of equal-height candidates is $m_k=P_k/p_{k j_k}$. It lies between one and the number of admissible intervals. A class with many similar contenders pays a penalty, even if it has plenty of total support. Its best address now has height $r_k/m_k$. One needs only one maximum and one sum per class. Class $a$ beats class $b$ strictly exactly when

$$\log r_a-\log r_b > \log m_a-\log m_b.$$

A singleton with higher class mass beats every address in the other class. If the wrong interval in the correct class already beats the target, no such correction can fix that mistake. These are pointwise results about the output, including cases in which no calibrated probability interpretation is warranted. Compare a prediction based on optical populations with the simple singleton rule before attributing a benefit to learning.

### Verification

The [kernel check](proof.json) includes the statements named expected_change, pythagoras, unique_minimum, correction_helps, frontier, correct_singleton, no_internal_repair and combine_maxima. The formal statements use real arithmetic on a dependent family of finite sets. Tied scores, missed letters, absent target spans, floating-point implementation and the probability that the eye chooses well require separate checks. Neither the proof nor a better class likelihood entails better answers.
