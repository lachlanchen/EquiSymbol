# What can the same picture tell two readers?

[Design](protocol.md) · [Mathematical proofs](../../../research/formal/VisualValues.lean) · [Lean 4.12 audit](proof.json)

Take one image in a prompt and one output coordinate of an attention head. Write $w_i$ for the weights it gives the image's $n$ patches. Their sum need not be one. Some may be zero. Let $P$ subtract the arithmetic mean within the image. The experiment learns a low-rank change $B A x_i$ to the value belonging to patch $i$. Detail subtracts the mean in the 128-dimensional space before applying $B$. Since subtraction of a mean commutes with the shared linear map, each column $d$ of the resulting changes satisfies $\sum_i d_i=0$. Images of different lengths have different means. A one-patch image gives zero.

## A sharp cost for answering two questions differently

Hold the entering states of one block fixed. Only values change at this block. Its queries and keys therefore assign the same weights as before. Let $a,b$ be the weights on the very same page patches in two requests. The page must have been processed with the same earlier history and positions. The change in the difference between their outputs in this coordinate is

$$
y=\sum_i (a_i-b_i)d_i=\langle P(a-b), d\rangle .
$$

Consequently $y^2\le\|P(a-b)\|^2\|d\|^2$. If attention changes only in the **amount** assigned uniformly to the page, the direct signal is exactly zero. Otherwise the least squared size of a zero-sum change giving the requested difference $y$ is

$$
\frac{y^2}{\|P(a-b)\|^2},\qquad
d_\star=\frac{y\,P(a-b)}{\|P(a-b)\|^2}.
$$

The first equality uses conservation. Cauchy–Schwarz gives the lower bound. Substitution of $d_\star$ proves it is attainable. The exact minimisation ranges over arbitrary changes with zero sum. Shared factors fitted on all the images may have strictly less freedom. See the kernel-checked statements `separate_questions`, `minimum` and `two_question_budget`.

## What the machine can check

Take $b=0$ and sum the inequality over the coordinates of a head. With the unrounded change matrix $D$, its direct contribution has norm at most $\|Pw\|\|D\|_F$. A reader that pools the whole picture uniformly sees only the part removed by centering. If the delivered value shift is $\widehat D$, an additional term $\|w\|\|\widehat D-D\|_F$ suffices by the triangle inequality. The audit measures this residual from actual stored outputs. Under the held-input assumption `vector_bound` and `residual_bound` apply coordinatewise. Later blocks can change the weights themselves through earlier residuals. This proof does not bound a final answer's error, certify comprehension or guarantee savings in the frozen decoder.

For the first training batch at the terminal weights, retain the actual queries and keys for the first answer at all ten altered blocks. Reconstruct the row of attention weights with the model's rotary positions, key normalisation, causal mask and shared key heads. For every image and head check the local bound numerically against independently computed double precision values. Include direct uniform pooling, centering drift and rounded residuals. For Level, report the observed mean component and the uncentred bound. Use only training materials for these checks. Separately exercise the exact causal cache, the stored visual interventions and the normal output alphabet.
