# When the best quotation is still a bad answer

[Design](protocol.md) · [Lean source](../../../research/formal/QuoteOrSilence.lean) · [Kernel check](proof.json)

Suppose a page answers seven questions in ten. Its small type makes the reader miss most of those answers. Knowing that the answer exists does little to establish that the particular marks it will show are right. In this experiment the action is whether to show the marks the reader actually chose.

## A decision frontier for an imperfect reader

Fix the camera and a deterministic choice of marks. At each observable state $i$ let $h_i$ be the mass of correct choices, $m_i$ of mistakes on answerable pages and $a_i$ of absent answers. The masses include the frequency of the state. Use the desired task mixture, here equal weight for positives and negatives. A policy $p_i$ can release its proposed quotation with any probability in $[0,1]$. Its expected score is

$$
U(p)=\sum_i a_i + \sum_i p_i(h_i-a_i).
$$

A missed location earns zero under either action. If the reader is free to change the quoted region, this argument applies to a fixed proposal at a time. It does not optimize the proposal network. At masses $(0.1,0.6,0.3)$ the right decision is to refuse, even though the page is likely to contain the answer.

Place a positive price $t$ on false publication. Let $H(p)=\sum_i p_i h_i$ and $A(p)=\sum_i p_i a_i$. The rule $g_i=\mathbf{1}[h_i\ge t a_i]$ maximizes $H-tA$ term by term. Hence **every policy retaining at least as many hits must also release at least as many unsupported quotations** as this rule. This statement includes randomized policies. A third logit for misses has no effect on the inequality. With logits for hit, miss and absence, compare hit minus absence with $\log t$. Only if these scores represent the relevant odds does this recover the true frontier.

A model can be far from this ideal. For $t=1$ the lost utility is bounded above by

$$
\sum_i |(h_i-a_i)-(\hat h_i-\hat a_i)|.
$$

Only a reversal of the decision costs anything. On a reversal, the magnitude of the true difference is at most the magnitude of the error in estimating it. The first seven Lean results cover the decomposition, logit comparison, frontier, loss bound and counterexample. This is a task-specific application of a likelihood-ratio decision rule. [Kamath, Jia and Liang](https://aclanthology.org/2020.acl-main.503/) study selective question answering under domain shift.

## Protecting correct proposals when the scores are imperfect

A second argument needs only the order of the scores. Choose $k=\lfloor0.08(n+1)\rfloor$ among $n$ calibration hits. Use the kth smallest score as the threshold and retain ties. When $k=0$ retain everything. To avoid using language labels in the decision, take the lower of the two language thresholds. This can reduce the number of correct refusals. It can only help retention.

Consider all $n+1$ ways of holding out one hit. Each threshold has strictly fewer than $k$ other scores below it when $k>0$. Pick the discarded hit with the largest score, if any. Every other discarded hit scores strictly below **that hit's own threshold**. There are fewer than $k$ such others, so at most $k$ hits were discarded altogether. The argument still works when the scores tie. It relies on retaining equality.

Lean verifies this counting argument, closure under taking the smaller threshold, and its finite probability consequence. If each held index has the same marginal chance $r$ of rejection, then $(n+1)r\le k$. Permutation symmetry is sufficient for this last premise. The proof does not require statistical independence within a trial. It gives no guarantee for a new domain with different scores, or when simulated calibration inputs are cleaner than real photographs. Compare the rank construction in [Angelopoulos and Bates](https://arxiv.org/abs/2107.07511). The measured retention of actual correct answers and the rate of unsupported releases remain separate tests.
