# The square root in a visual citation

Where should a reader put a marker when the answer is *no*? A recognizer can learn to point to one suggestive word, but a reader checking that answer needs to see the surrounding assertion. A location target can teach the **extent** of the evidence as well as its position.

Fix the entire visible request, including any earlier question. A finite distribution of acceptable nonempty annotations \(Y\) may remain. Write \(u_Y\) for the indicator divided by \(\sqrt{|Y|}\). A region equally wide in characters can be narrow or wide in the photograph. The mathematics here counts sites in reading order. The [experiment](protocol.md) also measures errors in mapping from the observed sites to printed ink.

## A loss for a decision

For a predicted mark distribution \(p\), consider the conditional loss in nats
\[
 L(p)=\mathbb E \sum_i u_Y(i)(-\log p_i).
\]
The actual auxiliary term multiplies this by \(0.25/8\). Let \(Z=\mathbb E\sqrt{|Y|}\) and \(q=\mathbb E u_Y/Z\). Summing the site contributions gives \(L(p)=Z\,{\rm CE}(q,p)\). Its ideal target is \(q\), with the boundary interpreted by a limit on any zero sites. A finite positive softmax need not attain a target with zeros.

For any admissible interval \(I\), including a cap on the number of marks that can be displayed, write \(s_p(I)=\sum_{i\in I}p_i/\sqrt{|I|}\). The value of a citation is
\[
 V(I)=\mathbb E\frac{|I\cap Y|}{\sqrt{|I||Y|}}=Z s_q(I).
\]
Thus one scalar per mark suffices to make the optimal decision for this similarity. The [decoder](../../../equisymbol/marked_support.py) searches all lengths up to the display limit. It squares the nonnegative scores and never splits a glyph.

Consider two disjoint intervals separated by a large gap. With probability 0.45 the annotation is one site and with probability 0.55 it covers sixteen. A loss that averages log loss within each interval gives the short region score 0.45 and the long one 0.1375. The square-root rule reverses that ranking, since their ideal scores are proportional to 0.45 and 0.55. The [test](../../../tests/test_marked_support.py) checks the actual winners including all other intervals. It is a counterexample to general equivalence, with no implication about relative performance on books.

## Cost of estimation error

For \(p>0\) define \(H^2=\sum_i(\sqrt{q_i}-\sqrt{p_i})^2\). The log inequality at each site, including the case \(q_i=0\), gives \(Z H^2\le L(p)-L(q)\). The change in the score **difference** for any two regions has square at most \(4H^2\), by Cauchy–Schwarz. In particular, if the prediction selects \(J\) and an optimal action is \(I\),
\[
     (V(I)-V(J))^2 \le 4Z\,[L(p)-L(q)] .
\]
For a specific competitor a positive predicted margin \(\delta\) preserves strict preference whenever \(Z\delta^2>4[L(p)-L(q)]\). The unknown conditional excess loss is essential here. A large observed margin alone provides no certificate that a displayed highlight or its answer is correct.

[Lean source](../../../research/formal/MarkedEvidence.lean) and [kernel record](kernel.json) give 19 checked results, including the loss decomposition, strict equality condition, comparison of squared scores, finite-action regret and strict margin bound. The proof checks real arithmetic. The numerical implementation uses binary64, with direct sums, close decisions and original-glyph checks recorded separately. Neural optimization, the answer loss, camera accuracy and the causal interpretation of highlighted regions are outside this theorem.

Run the kernel check from the repository root with the adjacent ILM mathlib installation.

~~~sh
python -m research.check_stream_theory MarkedEvidence
~~~
