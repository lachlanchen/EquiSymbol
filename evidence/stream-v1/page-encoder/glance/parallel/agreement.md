# When two prints must give the same excerpt

A reader has a finite set of legal locations. Printing the passage in another typeface, with or without a reciprocal substitution of Chinese forms, preserves the order of the cells. Both output distributions therefore live on exactly the same set, including repeated occurrences of the same image at different locations. The comparison excludes a substitution that deletes a cell or splits it in two.

Let $p$ and $q$ be the distributions for the two prints. Set $x_i=\sqrt{p_i}$, $y_i=\sqrt{q_i}$, and $a=\sum_i x_i y_i$. Both vectors have unit length. The squared Hellinger distance is $1-a$. Suppose the first distribution has a unique winner $i$ and the gap in square roots between that winner and the runner-up is $d$. The second print must retain $i$ as its unique winner when

$$
2(1-a^2)<d^2.
$$

To see this, let $z=x-ay$. An alternative $j$ that ties or beats $i$ has $y_j\ge y_i$ and hence $z_i-z_j\ge d$. Since $d^2\le 2(z_i^2+z_j^2)\le 2\Vert z\Vert^2=2(1-a^2)$, such a competitor would violate the inequality. With two choices and $q=(1/2,1/2)$, equality holds for every $p$. This explains the strict boundary. A stable error is possible because the proof uses no answer key.

## What is computed

The [training code](../../../../../research/train_stream_parallel.py) applies twice the squared Hellinger distance to the two **whole** distributions, without creating a consistency label from one of the outputs. The two images have their own independent dropout realizations during training. On valid choices, the reference implementation for a single pair computes $2-2\sum_i \exp((\log p_i+\log q_i)/2)$. The derivative of this term with respect to the first logits is $a p_i-\sqrt{p_i q_i}$. Illegal starts and ends have zero derivative. The [registration](jobs.json) compares this derivative plus the label loss to automatic differentiation on a repeated-answer fixture with padding.

For evaluation, define $u$ and $v$ by exponentiating half the logits after subtracting the respective maximum in each vector. Write $A=\sum u_i^2$, $B=\sum v_i^2$, $C=\sum u_i v_i$ and $g=u_i-\max_{j\ne i} u_j$ for the original winner $i$. Then the test reduces to

$$
2C^2 > B(2A-g^2).
$$

The [integer check](../../../../../radial/stream_print_stability.py) encloses the unnormalized roots. It rounds the left side down and the right side up. The input is an archived finite binary32 score at each valid offset, with negative infinity elsewhere. Each score is multiplied by $2^{26}$ before flooring, an exact scaling in binary64 in the admitted range. Subtracting two floors gives the grid address of half the score deficit to within one step of size $2^{-27}$. For this step $h$, the bounds $1-h \le \exp(-h)\le 1/(1+h)$ give two lookup tables with integer outward rounding. The high table advances by 65,536 low-table steps. A grid address past the tables uses zero and the last upper bound. The deployed test multiplies endpoints with 30 fractional bits before rounding the resulting roots out to 23 fractional bits. Even a maximum-length answer space has at most $960\cdot96$ terms, so $960\cdot96\cdot2^{46}<2^{63}$. The final squares and products use unbounded integers. Inconclusive comparisons remain inconclusive even if ordinary floating-point arithmetic favors agreement.

The [Lean file](../../../../../research/formal/StreamAgreement.lean) and [axiom report](../../../theory/agreement.json) cover the real inequalities, normalization, the tie boundary and the step bound. The integer code, model, rendering and loss implementation are checked separately. The [numerical tests](../../../../../tests/test_stream_print_stability.py) include the grid edges, 80-digit decimal exponentials, subnormal inputs, an exhaustive three-choice fixture, and the longest permitted input. This analysis establishes a property of two specified pictures conditional on the saved logits. It gives no guarantee for an unobserved font or a new question.
