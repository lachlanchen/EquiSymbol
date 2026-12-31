# What must a visual memory keep?

Suppose a reader highlights the date on a photographed page. Two pages can say the same date and use different handwriting. They have the same answer in type. A reader asked to return the marks of the date must preserve that distinction. The opposite collision also matters. Someone can supply two different readings of the same ink.

Fix the model and the set of questions allowed later, including any admissible history. Index the **distinct functions of the question** by \(p\). A function \(a_p(q)\) gives the decision, the proposed reply and the positions it cites. Include any other observable derived from the proposal in that function. Write \(S(a)\) for the positions whose original crops must be shown with decision \(a\), and let
\[
R_p=\bigcup_q S(a_p(q)).
\]
A complete observation is \((p,u)\), with \(u_i\) the crop at position \(i\). Its reply to \(q\) is the decision and the restriction of \(u\) to \(S(a_p(q))\).

Two observations give identical replies to every allowed question **if and only if** they have the same \(p\) and agree on every crop in \(R_p\). Equality of replies forces equality of the decision functions. Each position in the union has a witness question, which forces equality of the crop there. For the converse, all crops shown in any reply belong to the union.

## An exact count

For finite nonempty crop alphabet \(G\), suppose every assignment of crops to positions is possible for each \(p\). Any lossless intermediary for these replies needs at least
\[
\sum_p |G|^{|R_p|}
\]
distinct states. This is attainable. Save the decision class and the crops on its reachable positions. Restore all other positions to an arbitrary fixed crop. The required marks have not changed. Conversely, apply any exact encoder to the restorations of these minimal records. If two codes were equal, all future replies would coincide. That forces the records to be identical. The resulting injection gives the lower bound.

For example, a reader can always refuse, always show the first mark, or choose between two marks according to the question. With three possible shapes per position, the count is \(1+3+9=13\). A third mark used only for decoration adds no states. If inspection exposes the whole three-mark page for every policy, the count becomes \(3\times 3^3=81\).

## Scope

The count describes the Cartesian product of reading classes and possible raw crops. A fixed optical camera can impose correlations. Its actual range can require fewer states. The result gives a criterion for exact replay, without providing a way to enumerate a neural network's response functions on all questions.

The application allows inspection of every crop and reuse with other questions. It therefore keeps all original marks and an actual proposed sequence. It does not try to identify the smallest sufficient sequence. Layout, optical confidence and picture background are outside this interface. The Lean proof concerns the abstract response function. The [application test](protocol.md) separately checks serialization, the decisions of a trained reader, and the returned pixels.

[Lean source](../../../research/formal/ReadingAgain.lean) · [Kernel check](kernel.json)
