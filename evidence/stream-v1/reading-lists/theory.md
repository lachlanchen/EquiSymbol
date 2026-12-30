# A safe stopping rule for list length

The same picture can support both a person who needs every name exactly and a reader who wants to recover a useful subset. The [comparison](protocol.md) uses the original model and changes only its decision. The [numerical method](method.md) searches lengths in order. The question is whether a long answer it never tries could win.

## Choosing the parts

First pool all source addresses that spell the same sequence of visual marks. Consider a prediction of size $k>0$ and hold $k-1$ choices fixed. Conditional on all true groups except candidates $i$ and $j$, let $n$ be the number of true groups and $h$ the number of hits among those other groups. Under independent Bernoulli membership with probabilities $p_i,p_j$, taking $i$ instead of $j$ changes expected part F1 by

$$\frac{2(p_i-p_j)}{k+n+1}.$$

The $h$ terms cancel. The same sign survives averaging over the remaining groups. Thus a swap of a lower probability item for a higher probability one cannot lower this utility. Removing every inversion gives a sorted prefix. The proof for the conditional swap and averaging is in [PartRetrieval.lean](../../../research/formal/PartRetrieval.lean). It does not require independence of different *positions* once the model specifies the conditional law on groups.

The assumption has teeth. Suppose A is the entire list with probability $2/5$, otherwise the list consists of B, C and D together. At size one, B has higher marginal probability than A and lower expected part F1, $0.3$ against $0.4$. The proof file includes this numerical reversal.

## Which lengths need scoring?

Write $H$ for the number of hits in a prefix, $N$ for the true number of groups, $S=E[H]$ and $\mu=E[N]$. The upper bound $2S/k$ on expected F1 follows directly from $N\geq0$. For sorted probabilities, a tail of length $t$ and mass $v$ satisfies $kv\leq tS$, hence the upper bound cannot increase as groups are added.

The lower bound uses just one mixed moment. Suppose $E[HN]\leq cE[H]$. Then

$$E\left[\frac{2H}{k+N}\right]\geq \frac{2S}{k+c}.$$

To see this, multiply through by $(k+c)^2$, use the tangent at $N=c$ and take expectations. The pointwise residual is $2H(c-N)^2/(k+N)\geq0$. The moment condition holds with $c=1+\mu$ if every selected indicator has nonpositive covariance with the count of **other** true groups. This follows in particular for independent indicators.

The theorem `discard` combines these bounds. If a retained positive length has lower bound strictly above the current upper bound, every continuation of that sorted prefix loses. This remains valid for the best **nonempty** answer even if an empty answer scores higher still. The actual program scores the empty answer separately, retains the complete-set decision and adds numerical slack before pruning.

[Lean 4.12 checked ten results](kernel.json). They establish finite inequalities for the stated probability model. They do not prove floating-point quadrature, the adequacy of the model or equivalence of physical identities to the benchmark’s word normalization. Those are separate [numerical](parity.json) and empirical questions.
