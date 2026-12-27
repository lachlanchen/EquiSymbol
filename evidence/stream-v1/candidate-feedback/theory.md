# When a short message can preserve a reading

A one-way reader uses the same vectors for a passage whichever answers are printed under it. In Relay, each alternative also sends one vector back. Three facts guide the design of the [encoder](../../../equisymbol/candidate_feedback/network.py) and the [training loss](../../../research/candidate_feedback/fit.py).

**Identical markers need distinct views.** A marker starts with a common embedding at the same local position as its counterparts. With unrestricted attention, identical queries see the same ordered keys and values. They stay identical at every deterministic layer. Each marker must be linked to its own alternative. Under the stated mask, an edit in a second option can first affect that option's marker, then a common position, then the marker being queried. Two steps cannot suffice. A construction with two alternatives shows that three can. This assumes simultaneous updates, fixed geometry, equal initial common states and no side channel from an edit. Printing a longer option can change the geometry.

**How to normalize the incoming messages.** With $m$ common keys and $k$ markers, add $\log(m/(8k))$ to the dot products for just those markers as seen by the common positions. If the raw exponentials all equal $w$, their mass is $(mw/8)/(mw+mw/8)=1/9$. Replicating the whole list multiplies the two sums over markers by the same factor that divides their multiplier. Every coordinate of the normalized message survives unchanged in real arithmetic. Repeating just one alternative changes the sums. The constant 8 is a choice fixed before training.

**A certificate for a shared answer.** Let $t_i$ be the full reader's scores and $s_i$ the student's scores. For one print set $d_i=s_i-t_i$, $c=\sum_i d_i/k$ and $E=\sum_i(d_i-c)^2$. For every pair of alternatives,

$$ |(s_i-s_j)-(t_i-t_j)|^2\leq 2E. $$

If the teacher's lead over second place is $g$ and $g^2>2E$, the student has the same unique leader. At equality a tie is possible. Centring gives the tightest test of this form since any other shift $c'$ adds $k(c'-c)^2$ to the energy. The scalar term in training divides this energy by $k$ and compares the masked page with a complete page in the other typeface. The prediction test instead compares scores from the same intact page. Neither a small average training loss nor agreement on a particular page establishes correctness.

[Lean 4.12](../../../research/formal/CandidateFeedback.lean) checks all nine claims over abstract updates and real sums. See the [kernel audit](proof.json). The [scorer](../../../research/candidate_feedback/grade.py) represents the actual saved numbers as exact fractions. An [independent check](../../../research/candidate_feedback/recount.py) converts both score vectors to integers on a common binary scale and applies $kE=\sum_{i<j}(d_i-d_j)^2$. These calculations do not assume that two floating point attention kernels round identically.
