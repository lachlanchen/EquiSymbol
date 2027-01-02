# When is a quotation guaranteed to come from the page?

For a proposed reading \(p\), recorded marks \(s\) and possible starting offset \(i\), keep a suffix \(t\) precisely when

\[
  p=b\,s\,t,\qquad |b|=i.
\]

At the empty answer all possible starts are live. To append a run \(r\), keep \(t\) at \(i\) exactly when the previous state kept \(r\,t\) there. Associativity gives the same equation with \(s\,r\) in place of \(s\). Induction shows that the surviving intervals are exactly the contiguous occurrences for any segmentation of the reply. A stop makes no change to them. The [writer](../../../equisymbol/answer_runs/decoder.py) returns the first span, its multiplicity and the corresponding strip of original and read cells. It never has to choose a specific occurrence in order to keep writing.

Two runs that cover a word together and one run that covers it alone therefore give the same final set of occurrences. They can give different subsequent language scores. An image outside the writer's alphabet is retained in the input and excluded from every candidate span that would cross its unread location.

## The cost of constraining an answer

Let \(A\) be the set of actions that fit the remaining width and \(B\subseteq A\) those preserving an interval, with stop present in both. At a common neural history, use a strict order of higher score followed by smaller address. If the free maximum lies in \(B\), it wins there too. At the first difference under identical scores the free choice must therefore be inadmissible. If the model wants to stop immediately, this restriction cannot make it answer. This gives a testable lower bound on refusals with the page restriction. It gives no guarantee of equal meaning.

The conditional probability of a retained run is \(p(r)/p(B)\) for the width-limited law \(p\). A location with almost no viable alternatives can make a weak choice look certain. The trace therefore records the unconstrained maximum, its mass, the selected action and its conditional probability, the retained mass, and the number of live offsets. A valid quotation can contain a reading error or answer the wrong question.

[Lean 4.12 source](../../../research/formal/AnswerRuns.lean) and [kernel record](kernel.json) cover the occurrence invariant, absence of unread marks, and the order argument. The proof takes the code's ordering and admissible set as hypotheses. It does not formalize the vision encoder, attention, floating-point operations or Python implementation. The [tests](../../../tests/test_answer_runs.py) enumerate overlapping matches, ties and split runs. The [replay](../../../research/answer_runs/verify.py) independently enumerates all slices and checks the raw and read layers of each cited packet.
