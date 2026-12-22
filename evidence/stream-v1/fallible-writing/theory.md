# When can handwriting mislead the eye?

[Experimental decision](protocol.md) · [Lean 4.12 proofs](../../../research/formal/FallibleWriting.lean) · [Kernel report](proof.json) · [Decision code](../../../equisymbol/visual_dialogue/fallible_writing.py) · [Fitting code](../../../research/fallible_writing/envelope.py)

A map $B$ expresses where a word might be before the reader sees its own reply. The comparison with the reply multiplies each mass by $r_i$, giving $A_i=B_i r_i$. In this study $r_i=\exp(16(c_i-1))$ for cosine similarity $c_i$. Weak support for a location may mean the word lies elsewhere. It may also mean the reader wrote the wrong word.

## The distinction between two mixtures

Let $U=\sum A_i$ and $V=\sum B_i$. A reference contribution of weight $t$ to the unnormalised field gives

$$
 \frac{(1-t)A_i+tB_i}{(1-t)U+tV}
 = \rho\frac{A_i}{U}+(1-\rho)\frac{B_i}{V},
 \quad \rho=\frac{(1-t)U}{(1-t)U+tV}.
$$

At an interior setting, $\rho$ increases strictly with $U/V$, the mean agreement with the reply under the question map. Two scenes can have the very same *normalised* distributions yet lead to different choices. When every optical match weakens by the same factor, the normalised ranks stay fixed but their influence falls. Normalising both inputs first removes this effect. We fit that control separately.

There is a useful restriction on which changes are possible. Let $i$ win at $t$ and $j$ at $u>t$. Multiply their respective optimality inequalities by $1-u,1-t$ and add. This gives $(u-t)(B_j-B_i)\geq0$. The weights $u,t$ instead give $(u-t)(A_i-A_j)\geq0$. Thus increasing scepticism moves the chosen point up in the original map and down in raw matching mass, allowing ties. It need not improve the actual answer.

## What can be decided before measuring the similarity?

Suppose every unknown $r_i$ lies in $[l_i,u_i]$ and $B_i\geq0$. Site $w$ wins strictly for every assignment in this box exactly when

$$
 B_w ((1-t)l_w+t)> B_j((1-t)u_j+t)\quad\text{for every }j\ne w .
$$

The adverse assignment is attainable by placing the winner at its lower bound and all rivals at their upper bounds. This proves necessity as well as sufficiency. A shared embedding can rule out some combinations of multipliers, so necessity concerns the stated box. With all multipliers between zero and one, a site below $t$ times the largest map mass cannot win. The numerical study keeps every site.

## An exact fitting certificate

Let $D=2^{60}$. After exponentiation in binary64, clear one common denominator within each example. Every score is now proportional to an integer line $s_i(k)=(D-k)A_i+k B_i$. At equal scores prefer the earlier site. For a proposed winner on $[l,h]$, check it against every site at both ends. For each difference $d$ in scores,

$$
 (h-l)d(k)=(h-k)d(l)+(k-l)d(h).
$$

The difference stays nonnegative, and stays strictly positive against any earlier rival. Singletons need only one check. Sort the union of interval starts across training examples. Between successive starts all answers are constant. The leftmost maximiser of the number of correct locations among these representatives is the leftmost maximiser on the whole lattice. The argument applies even to rewards coupling several questions.

The implementation sorts the lines by increasing slope, retaining the best intercept at equal slope. For a later slope bigger by $m>0$, the first integer where it wins against the previous line is the ceiling of $(b_{\rm old}-b_{\rm new}+\delta)/m$, with intercepts $b$ and $\delta=1$ if the new site loses equal scores. Remove the previous line when this point precedes or equals the start of its cell. This is a discrete version of [upper-envelope fitting](https://aclanthology.org/D08-1076/). Recompute every endpoint by direct search, verify the partition and sum the changes in reward. Time per question is $O(n\log n+n h)$ for $n$ candidates and $h$ nonempty cells, including verification. Sorting the pooled events adds $O(H\log H)$ work for $H$ cells over the full population. No interpolation of box coordinates or rewards is needed.

## Returning a crop with a spelling

For site masses $a=(1-t)A_i$ and $b=tB_i$ let $y$ be the writer's answer and $z$ the local reading. An action choosing this site with spelling $w$ earns expected unnormalised value

$$
 a+b+a[ y=w ]+b[ z=w ] .
$$

The first two terms count being at the right site. The remaining terms count being there with the right reading. If both routes give the same reading, they contribute together. Otherwise add $\max(a,b)$ and use its spelling. Maximising this sum over sites is optimal even among all possible strings in this model. A single allowed action is represented by $z=y$. This model treats the candidate address as a discrete target and a branch as specifying the correct spelling. Real annotations allow overlapping crops and both readings can be wrong. The experiment checks the actual overlap and text directly.

The 14 formal results include `posterior`, `monotone_path`, `robust_iff`, `certify`, `exact_fit` and `optimal_reply`. They establish the algebra, the conditions sufficient for global optimisation and the optimality of the joint action under the stated reward. They do not verify a neural network, the Python implementation, its floating-point exponentials or the generalisation of a setting between languages.
