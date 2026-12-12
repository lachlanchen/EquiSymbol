# An image and its neighbours

On a proposed line let \(v_i(a)\) be a calibrated probability from the current crop, with zero outside the 190 fitted sign classes. For the adjacent-count matrix \(C\) and its smoothed joint \(J\), the [positive-status rule](status.md) and [formula](plan.md) give

\[
  W(a,b)=\left[\frac{J_{ab}}{J_{a+}J_{+b}}\right]^\lambda,\qquad
  P(x)\propto\prod_i v_i(x_i)\prod_{i\sim i+1}W(x_i,x_{i+1}).
\]

The ratio is one for a statistically independent pair before exponentiation. Common signs do not automatically receive another marginal frequency bonus. An edge to the right multiplies the corresponding row of \(W\) by the eye of its destination. On the left the row comes from the transpose. For either outward list of edges, the sum of all path weights is a vector with the recursion

\[
  M_{\varnothing}(a)=1,\qquad M_{f::s}(a)=\sum_b f(a,b)M_s(b).
\]

At a given position the two lists terminate at the gap or line boundary. Eliminating the left and right paths gives the weight \(v_i(a) M_L(a) M_R(a)\). Neither message uses the current crop. Scale factors common to every alternative cancel. This allows normalization at each step. It also makes an intervention possible. Keep the entire local eye, and substitute the product of the two messages from another tablet.

Each marginal mode maximizes expected credit for that position. Summing expected credits proves the rule for the number of correct signs. A single most probable transcription need not do this. For two binary sites with masses 35, 34, 1, 30 in row-major order, the joint mode is 00. The separate modes give 01.

[Lean derivation](../../../../research/formal/StreamClay.lean) · [Axiom audit](../../theory/clay.json) · [Runtime](../../../../radial/stream_clay_context.py) · [Exhaustive path checks](../../../../tests/test_stream_clay_context.py)

The proof concerns real arithmetic on a given chain. Exhaustive fixtures compare the floating-point marginals with full enumeration up to five positions and five classes, including boundaries and reversed transitions. They also replace a site's own eye and check that neither incoming message changes its product there. The archived photograph comparison uses a separate geometry test. A correct conditional class need not rescue a missed box. The descriptive frequency bands count zero, one, two through nine, or at least ten photographs of the labelled sign in the training boxes.
