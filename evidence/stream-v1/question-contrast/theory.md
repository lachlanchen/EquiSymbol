# What is lost when two replies are distinguished by a mark?

[Experiment](protocol.md) · [Lean source](../../../research/formal/QuestionContrast.lean) · [Kernel audit](proof.json)

Consider two requests about one image. A sign may say “Central” and underneath it “Closed”. Distinguishing these answers requires more than returning the common capital C. A writer that can issue either a whole word or separate characters may have several different ways to begin the right reply.

## The event to predict

Keep the same page and the same preceding action history. Each request gives its own probability law on the next action. An action follows a path in a tree whose edges describe a physical output and its boundaries. For the two reference actions, find the first node where the paths take different edges. Let $X$ and $Y$ be all leaves below these two edges. The events are disjoint even when one action would have stopped where the other continues. A leaf can be a member of $X$ without being a correct answer to either question.

Take independent draws under the two laws, conditional on their common history and the two questions. Suppose we learn that one draw took each edge, without learning which question went with which edge. For $i\in X, j\in Y$ write

$$
u_{ij}=p_1(i)p_2(j),\qquad
v_{ij}=p_2(i)p_1(j),\qquad
U=\sum_{ij}u_{ij},\qquad V=\sum_{ij}v_{ij}.
$$

Conditional on this observation, the chance that the first question goes with $X$ is

$$
\bar r = \frac U{U+V}
  =\frac{p_1(X)p_2(Y)}{p_1(X)p_2(Y)+p_2(X)p_1(Y)} .
$$

We need $U+V>0$. The calculation uses four sums even for large sets. Factors multiplying all weights of one question or all weights of either branch across both questions cancel. These factors can include normalising constants. A common preference for an individual leaf **within** a branch need not cancel. Equal odds give exactly one half. A reader that ignores the question gets one half whenever both branches have positive mass.

## A sharp condition for preserving the information

Let $r_{ij}=u_{ij}/(u_{ij}+v_{ij})$, assuming positive mass for each pair. A prediction $z$ incurs unnormalised squared loss $B(u,v,z)=u(1-z)^2+vz^2$. Completing the square and summing gives

$$
\begin{aligned}
 B(U,V,z)-\sum_{ij}B(u_{ij},v_{ij},r_{ij})
 &=
 \sum_{ij}(u_{ij}+v_{ij})(r_{ij}-\bar r)^2\\
 &\quad+(U+V)(z-\bar r)^2 .
\end{aligned}
$$

The first term measures the cost of hiding both leaf identities. The second measures the cost of a wrong forecast from the visible event. Divide by $U+V$ to express the two costs as conditional expected squared errors. The unique optimum from the visible event is $\bar r$. It is as good as observing both addresses **if and only if every pair of leaves has the same conditional odds**, equivalently $u_{ij} V = v_{ij} U$ on this positive support. The zero-mass case can be dropped before applying the result.

This is why a control that learns the first different action is informative. For one pair of addresses the competing weights might be 12 and 1. A second admissible address can add 3 and 20. The pooled odds favour the opposite assignment. A larger group can share more training signal, while concealing information that the writer will need to spell the answer.

## What an improvement would mean

A predictor can be confidently right about the assignment and always write an unrelated word. Give the first question weights $(s,1,2s)$ on $X,Y,Z$ and the other $(1,s,2s)$ with $s>1$. Normalising each row preserves its order. Both modes are $Z$. Yet the assignment error $1-\bar r=1/(s^2+1)$ can be arbitrarily small. We keep ordinary teaching of the entire answer, and test independent writing without the competing answer or question present.

The probability argument concerns a particular sampling law. Real reference choices can be dependent. Sorting, selecting pairs, drawing a fork from references, truncating targets or taking a preferred reference can depend on the orientation. The interpretation is exact if the observation mechanism weights both assignments equally within each reported event and the two conditional draws have the stipulated law. The algebra alone cannot certify calibrated answers on a benchmark, causal visual attention or better generalisation.

## Verification

The Lean file proves the finite product rule, the exact penalty and both directions of the equality condition, strict scoring, cancellation, ties, a reversal and the counterexample. It reasons from finite real weights. The tree construction, learned probabilities and independent-draw interpretation are modelling and implementation assumptions. The [audit](proof.json) checks 18 declarations in this module using Lean 4.12.0. It does not certify the floating point implementation.
