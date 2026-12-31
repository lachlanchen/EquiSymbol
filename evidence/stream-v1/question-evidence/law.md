# Where to sum out the kind of question

[Lean statements](../../../research/formal/QuestionEvidence.lean) · [Kernel checks](kernel.json) · [Python](../../../equisymbol/question_evidence.py)

The network sees the current question's visual addresses. Call the probability of those observations under the conversational reader $d_t$ and under evidence source $i$ the probability $a_{it}$. Consider a model in which the two readers have equal prior weight, and the three sources within the evidence reader have conditional shares $w_i>0$. If the four logits are calibrated for these priors, their exponentiated differences from the conversation logit equal $b_{it}=w_i a_{it}/d_t$ wherever $d_t>0$. The existing weights in the training loss balance the two readers. Within the evidence reader the relative weights are the observed question counts.

Suppose the questions are independent conditional on the source. The first observation gives $b_{i1}$ against conversation for each source. Each subsequent observation multiplies that component by $b_{it}/w_i$. Multiplying by $b_{it}$ again would charge for the prior a second time. With a persistent source the total odds are

$$
\sum_i w_i \prod_{t=1}^T\frac{b_{it}}{w_i}
= \frac{\sum_i w_i \prod_t a_{it}}{\prod_t d_t}.
$$

The reader needs to remember three running sums of log likelihood ratios. The accumulated log odds for a fresh source at each question use a single running sum. These compare different hypotheses about a sequence. Neither needs to see another question in advance.

## When the order of operations matters

For two questions, write $x_i=a_{i1}/d_1$ and $y_i=a_{i2}/d_2$. The difference in odds between the two hypotheses is exactly the weighted covariance of $x$ and $y$ across the evidence sources. Two high scores on the same source can therefore change the decision toward extracting evidence. Two high scores on different sources can reverse it.

With two equally likely sources and the same likelihood ratios $(3/2,1/4)$ twice, the persistent odds are $37/32$ and the independent odds $49/64$. With ratios $(2,1/4)$ followed by $(1/4,2)$ the persistent odds are $1/2$ and the independent odds $81/64$. The Python checks split the second source into two identical halves to exercise the actual three-component implementation.

The seven kernel checks cover the update, the first observation, both factorizations, the general and two-source covariance formulas and both reversals. The code evaluates logits in floating point. Tests enumerate all independent assignments through six turns, including $3^6=729$ paths for the longest sequence. These calculations establish algebraic identities. Calibration, conditional independence and the value of the answer returned by each reader are empirical questions.
