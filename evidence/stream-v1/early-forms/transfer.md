# When does a later view identify an early drawing?

Suppose that an early shape is compatible with several modern readings. What does the reader learn when it predicts the optical distribution of the later drawings on its page?

Fix an observation of the early shape. Index the possible later views by \(i\), with conditional weights \(w_i\) summing to one. If their optical distributions are \(t_i\), the average is \(p_a=\sum_i w_i t_{ia}\). The expected cross entropy of a prediction \(q\) is precisely \(H(p,q)\). This identity holds even if the views disagree completely. It concerns an unrestricted prediction at one conditioning event. The actual model shares coefficients across pages, fits finite observations and carries a penalty.

With natural logarithms and \(q_a>0\), the excess over \(H(p,p)\) obeys

\[
 \sum_a(\sqrt{p_a}-\sqrt{q_a})^2 \le H(p,q)-H(p,p).
\]

The inequality follows from applying \(\log x\le x-1\) to \(\sqrt{q_a}/\sqrt{p_a}\), treating zero target coordinates separately and cancelling the two total masses. This proves optimality of the conditional average when attainable. For a model with a softmax restricted to positive probabilities, a distribution with exact zeros may only be approached.

## Two errors must be small

Write \(r^2\) for an upper bound on the conditional excess. Suppose the later reader underweights the true leading name and overweights a rival by at most \(d\) each in square-root coordinates. Then a true square-root gap above \(2(r+d)\) preserves this ordering. The student may have a very small prediction error \(r\) while the optical bias \(d\) remains large. Shared early shapes can also have a small or zero true gap. Even perfect prediction of a later view would then be weak evidence for an individual printed heading.

The gap condition is sufficient. No claim is made that it holds on any particular photograph. In particular the optimizer's average loss includes irreducible entropy, finite-sample effects and regularization. It is not a bound on the conditional excess on a new page. The [paired trial](protocol.md) measures identification directly. Cycling the later views within a volume leaves the total loss of a fixed prediction unchanged. A gain over that control must use more than the frequencies of possible answers within the volume.

All nine results are in [EarlyForms.lean](../../../research/formal/EarlyForms.lean) with the [Lean 4.12 check](kernel.json). The equalities apply to exact real arithmetic. Relabelling the two probability vectors in the same way preserves the objective. A deterministic character order still breaks a tie when only one reply can be shown.
