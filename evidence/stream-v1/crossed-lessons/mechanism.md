# Does the second page distinguish the two subjects?

[Main comparison](protocol.md) · [Scoring rule](../../../research/answer_bridge/learning.py) · [State at entry](../carried-answer/carry.json)

Before selecting the new pairs, fix an internal measurement on the first 64 pairs of the new training course. Read both versions of each pair from their training ink with the annotated subject visible. Use the starting weights and each terminal fit once. Use CPU float32 inference, no update. This diagnostic checks a training mechanism. Only the independently reserved printed pages and the replies the model generates for itself can qualify a new reader.

For any one of these shared pages, write $z(s,p)$ for the log probability of copying the indicated sites for the first answer divided by the probability of copying the indicated sites for the second, on subject strip $s$ and question $p$. Sum all equivalent site and window masses before taking logs. Write $u,v$ for the two subjects and $p,q$ for the questions. The course uses these two assignment margins.

$$
a=z(u,p)-z(v,q),\qquad b=z(u,q)-z(v,p).
$$

Ordinary training uses the intact margin $a$ twice. Crossed training uses $a$ and $b$ once each. Each pair penalty is $L(t)=\log(1+\exp(-t))$ before weighting. In the fit, the model generally changes between these two updates. Evaluate both at one fixed state here.

Measure the following, for each of the three states.

* Count positive margins for both assignments. Count cases with a positive response to the correct subject at each fixed question, $z(u,p)>z(v,p)$ and $z(u,q)>z(v,q)$. Count pairs where each of the four prompts favors its intended set of sites over the other set.
* Give mean intact and crossed penalties, the mean penalty at $(a+b)/2$ and the nonnegative difference between the average of the two penalties and this last quantity. Check the inequality and its exact decomposition independently at higher precision. Count pairs below the strip-blind floor of one bit per assignment. Include all admitted pairs. No accuracy claim for unfamiliar material follows from any count here.
* Verify stored site addresses and unchanged rival spans. Keep scores and packet addresses private. Use a single CPU core and at most 10 GiB without swap, within the study's time and storage limits.
