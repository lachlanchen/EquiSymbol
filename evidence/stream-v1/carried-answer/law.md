# What does a changed answer tell us?

Hold the receiving page and original question fixed. Replace only the inserted reply. If one reply yields a date and the other yields an unrelated phrase, an observer who knows both possibilities can identify which strip the reader received. The reader might still be wrong twice.

[Experiment](crossing.md) · [Lean source](../../../research/formal/CarriedFacts.lean) · [Kernel record](kernel.json) · [Replay command](../../../docs/reading-mathematics.md#check-the-statements)

## A finite set of interventions

Let $i$ have positive probability $p_i$ on a finite set of choices, with $\sum_i p_i=1$. The deterministic observation $x_i$ could be a strip, a packet of predicted marks, or a refusal. Put

$$
m_x(i)=\sum_{j:x_j=x_i}p_j,\qquad
I(x)=-\sum_i p_i\log m_x(i).
$$

Each distinct output contributes minus its probability times the log of that probability. For a deterministic reader this output entropy is also the mutual information between the chosen input and the output. The Lean development uses this explicit sum as its definition. Divide by $\log 2$ for bits.

If a later observer sees only $g(x)$, the following identity gives the loss in nats.

$$
I(x)-I(g\circ x)=
\sum_i p_i\log\frac{m_{g\circ x}(i)}{m_x(i)}.
$$

Every group of previously identical answers remains together. A group gets strictly larger exactly when it merges with another group of positive mass. Thus the loss is nonnegative and is zero precisely if the next observer distinguishes all distinct realized values. This condition concerns the observed outputs. It does not require $g$ to be one-to-one elsewhere. In a glyph reader two drawings could be different and still have the same transcription.

## Two equally likely choices

With a fair choice between the two actual replies, a fixed question contributes one bit if and only if its two outputs differ. This follows because both group masses then equal $1/2$. If the outputs coincide both masses equal one. For a fixed pair we use two observations.

1. Inspect the complete visible reply packet, with one distinct state for declining.
2. Inspect which of the pair's two different final answers it matches, or neither.

The second observation is a function of the first, with the reference pair fixed and a deterministic spelling projection. A switch from the correct fact to the other fact counts for both. A change in the appearance of the same incorrect answer may count for the first alone. An exchange with no effect on the packet counts for neither. The mean over questions with both calls present is **conditional on the question and page**. This requires the observer to know the pair of possible responses for each question. It does not show that an arbitrary downstream reader can decode a message. Missing calls stay in the task score but cannot contribute to this calculation.

The [nine checked statements](kernel.json) establish the finite sum identity, inequalities, equality condition and two-choice specializations. The experiment separately checks that the receiver was given the stated marks. The only allowed axiom dependencies are propositional extensionality, classical choice and quotient soundness.
