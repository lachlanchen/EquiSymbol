# Three readings of four alternatives

[Study](protocol.md) · [Measured alphabet and arrangements](../../../equisymbol/visual_dialogue/diagram_coupling.py) · [Lean statements](../../../research/formal/DiagramCoupling.lean)

The registered trial reads four crossed sheets. Can we remove one pass? This additional calculation is fixed before observing answers, labels or scores. It uses exactly the registered measurements, without changing the primary test. The counts of duplicate and empty alternatives and the script coverage were inspected while testing the input layer.

For an option $i$ in reading $r$, there are four coordinates. The first is the identity $i$. The vertical position is $s=i\oplus r$. The printed letter is $m=i\oplus\rho(r)$. The last coordinate $t=i\oplus\rho^2(r)$ is never printed. Here $\rho$ rotates the three nonzero indices and $\oplus$ is componentwise addition modulo two. For each fixed value of one coordinate, each of the other three coordinates and the reading index take every value once.

Centre each row of four original-option logits, removing any shared additive quantity such as the log normaliser. Call the resulting table $Z$. Compute the mean on each coordinate, denoted $E_i,P_s,L_m,U_t$. For **every** such table,

$$
 Z_{ri}= E_i+P_s+L_m+U_t.
$$

All four means sum to zero over their own index. Averaging over the sixteen addresses makes their cross products vanish. Their mean squared sizes therefore sum to the mean square of $Z$. This is the order-four orthogonal array behind the [Latin square](https://www.itl.nist.gov/div898/handbook/pri/section3/pri3321.htm) comparison. It separates additive effects. A large $U$ shows failure of the additive model but small $U$ alone need not establish semantic evidence. In particular, because each pair $(s,m)$ occurs once, a joint response to position and letter can imitate an arbitrary option effect. Under conventional lettering, the four reads at fixed option encounter exactly the same four position and letter pairs. That comparison cancels even an arbitrary bias depending jointly on those two variables, provided it is shared across options and readings.

If the response is additive in option, row and printed mark, the four centred readings at fixed $t$ sum to zero. Each missing entry is determined by its three companions. For a general table, reconstructing it this way incurs the **exact** error $-4U_t$. Thus the average score for option $i$ estimated with reading $a$ absent is

$$
 \widehat E_i^{(-a)}=E_i-U_{i\oplus\rho^2(a)}.
$$

The right side looks as though it needs four readings. The left side needs just the other three. A gap greater than the range of $U$ at the four-read decision is sufficient for all four possible omissions to preserve its winner. The range requires the fourth reading to check. It is a retrospective criterion.

Evaluate the expression from three inputs and compare it with the right side from four. Use omission of reading 3 as the fixed candidate and include all four omissions in the report. Measure how often the sufficient condition holds, disagreements with the four-read choice, correctness against the original option index and the paired interval for three minus four, using the same diagram clusters, seed and draws. Require a lower bound above −0.01 and fewer than 5% changed answers to consider three readings as an alternative for a crossed measurement that also passes the original decision. A 25% reduction in sheet evaluations need not reduce latency by a quarter. Compare actual reading cost separately. Do not select the most favourable omission.
