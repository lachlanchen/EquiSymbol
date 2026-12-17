# Predicting an order independently of spelling

[Training design](protocol.md) · [Input counts](course.json) · [Lean source](../../../research/formal/StreamDrawingOrder.lean) · [Kernel check](axioms.json)

The same picture may occur next to several captions on a page. Counting each address as a distinct target would make a correct prediction look wrong. Assign the same coordinate to all positions with equal underlying 48-pixel arrays. Let $h(a)$ give the local coordinate of position $a$. For a probability distribution $w$ over positions the prediction in coordinate $i$ is $p_i=\sum_{a:h(a)=i}w_a$. This preserves the total mass. For any fixed representation $f$, $\sum_i p_i f(i)=\sum_a w_a f(h(a))$. Both equalities hold even for repeated pictures. The code neither sorts the prompt nor passes these coordinates to the serving model.

## What the loss rules out

Write $p_j$ for the prediction in slot $j$ before any response has been emitted. With equidistant unit codes $e_u$, the order loss is $E(u)=\sum_j\lVert p_j-e_{u_j}\rVert^2$. Consider a rival order $v$. For each position, splitting the two squared distances about the midpoint gives

$$
\|p_j-e_{u_j}\|^2+\|p_j-e_{v_j}\|^2
=\tfrac12\|e_{u_j}-e_{v_j}\|^2
+2\left\|p_j-\tfrac12(e_{u_j}+e_{v_j})\right\|^2.
$$

Consequently $E(u)+E(v)$ is at least the number of changed slots. If at least two slots differ and $E(u)<1$, the predictor strictly prefers $u$ to $v$. A predictor giving the same vector in two slots for distinct pictures must spend at least one unit of error in those two slots. Predicting the common midpoint attains one. In the unordered control that same midpoint incurs zero error on a pair. Two nearly identical optical representations can have an arbitrarily small separation. Assigning one local coordinate to each different picture keeps the separation fixed.

The unit threshold refers to the unweighted auxiliary loss on a single sequence. It does not refer to average training loss or imply correct free replies. The auxiliary predictor is removed from the trained model. A gain in what the writer actually returns must be measured after removal.

## Corpus

The projection expanded all 129,440 replies and matched 153,458 future drawings in 103,555 of them. There were at most six drawing occurrences in a reply and 21 in a source. A total of 80,601 input records had two or more distinct drawing choices. The blinded inference archive contains 512 distinct rewordings of old questions, each with two page layouts. None has an exact question-text match in the indexed training and suffix screen. Familiar names, stages, pages and language patterns remain possible.
