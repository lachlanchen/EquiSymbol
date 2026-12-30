# What makes a second reading worth its cost?

A small reader answers first. With probability $x_i$ a second reader takes over request $i$. The second reader can correct a mistake or replace a correct quotation with a wrong answer. What matters in choosing requests is the **change** in expected quality. Low confidence in the first answer alone may be of little help.

[Experiment](protocol.md) · [Derivation in Lean](../../../research/formal/SecondReader.lean) · [Kernel record](kernel.json) · [Computations](../../../research/second_reader/policy.py)

## A comparison with the same budget

Let $c_i$ include the frequency of request $i$ and its additional reading cost. With one unit per call, $c_i$ is just the frequency. With a time budget, multiply by the additional time per call. Write $g_i$ for the expected improvement per unit of additional cost, on requests of positive cost. Thus $c_i g_i$ is the contribution to expected improvement if we always ask for a second reading. Costs add. The comparison does not cover queuing or changes to the model when both systems share a device.

Let $C=\sum_i c_i$, $B=\sum_i c_i x_i$, $G(x)=\sum_i c_i x_i g_i$. A uniform lottery sends each request with probability $q=B/C$ for $C>0$. The advantage over this lottery satisfies

$$
C\{G(x)-G(q)\}
=\sum_{i,j} c_i c_j x_i(1-x_j)(g_i-g_j).
$$

To see this, expand the right side into $G(x)(C-B)-B[G(1)-G(x)]$. In the experiment, we match inside each collection and display, so the identity applies separately to each. For a fixed number of calls selected uniformly without replacement, the same marginal probabilities give the same expected gain. No assumption about independence between answers enters this calculation. When referral costs vary, matching call count and matching time generally give different answers.

## What the small model would have to estimate

Suppose a model predicts a rate $s_i$. Set a price $t$. Refer at $s_i>t$, keep at $s_i<t$, and allow either choice or a mixture at equality. Let $y$ use the same budget. The term $\sum_i c_i(y_i-x_i)t$ vanishes. For this decision rule,

$$
(y_i-x_i)(s_i-t)=-|y_i-x_i|\,|s_i-t|.
$$

A uniform error standard can be needlessly demanding. Given separate bounds $|g_i-s_i|\le e_i$, the exact margin yields

$$
G(y)-G(x)\le\sum_i c_i|y_i-x_i|\,(e_i-|s_i-t|).
$$

Requests whose allocation does not change incur no penalty. If the errors at every request fit its margin, the rule is optimal among all randomized choices of the same expected cost. The oracle for a fixed number of calls follows by using the actual gains as scores and the last admitted gain as the price. The experiment obtains an upper bound from that oracle after scoring. Real readers do not have those gains when answering a new question.

For a common error bound $d$, the coarser estimate is $2d\min(B,C-B)$. Indeed the total cost moved is at most $2B$ by adding the two review probabilities, and at most $2(C-B)$ by adding their complements. The coefficient two is sharp. For two unit-cost requests let both scores be zero, let the rates be $-d,d$, and choose opposite requests at the tie. For $0<d\le1$, these differences are possible even with quality scores restricted to the unit interval.

## Why test the threshold on real requests?

The simple rule in this study uses a majority of native action mass. On a readable answer of mass $p_i$ it amounts to using $s_i=1/2-p_i$ and price zero, breaking ties toward review. Missing or empty answers always go to the second reader. This would estimate the improvement per call if the second reader always achieved mean quality one half and the first reader's expected quality were $p_i$. Neither assumption follows from the model. An action may have many ways of writing the same correct answer, the question may have been misread, and both readers may fail on the same passage. We therefore measure both matched lotteries and preserve the two models' original results. A mathematical bound on a selection rule is not a guarantee of a correct reading.
