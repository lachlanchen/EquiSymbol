# How far can a reader go without seeing the key?

The [registered negative queries](protocol.md) often have the same length as an actual heading. This supplement fixes a check on length before training the relation models. A reader can see every picture and line on the printed page and know the number of query cells. Can it attain the positive and negative goals together if it never looks at their shapes?

Evaluate a stronger adversary. After joint production, the independent replay and the [primary judgments](evaluation.md), give it even the printed answers. Partition the requests by (page, key length). For each class, let $A_i$ be all representable intervals satisfying both overlap thresholds for the first field of positive request $i$, and $B_i$ the corresponding set for its second field. If the two returned addresses are $x,y$, the number of successful positives is

$$r(x,y)=\left|\{i:x\in A_i\}\cap\{i:y\in B_i\}\right|.$$

For each interval collect its exact set of positives as a bit vector. Only distinct sets matter, so maximize the intersection size over pairs of those vectors. This costs far less than comparing every possible interval on the page to every other one. Put $r=\max r(x,y)$ with zero allowed. Let $n$ be the number of negatives in the class.

* Without requests for absence, a blind reader can get at most $r$ positive pairs. An assignment attaining that value exists by finite maximization.
* With both kinds of requests, blanking both fields succeeds on the $n$ negatives. Returning two locations succeeds on at most $r$ positives and loses all $n$ negatives. A mixed response succeeds on neither. The optimum number of correct decisions in the class is therefore $\max(r,n)$. The class optima add, since the action is an unrestricted function of the page and length. The [formal note](../../../../../research/formal/InkAddress.lean) includes the underlying contradiction for identically observed requests with opposing outcomes, and the single-pass displacement proof.
* For micro accuracy under a false acceptance limit of 10%, spend $n$ negative mistakes to claim $r$ positive hits in each class. Exactly optimize the zero-one knapsack over classes using an integer budget equal to the floor of one tenth of the number of negatives. For exchange controls restrict also to recipient and donor having **the same length** and compare the original and exchanged locations. Report counts separately for each print and split.

Report the three finite optima and the actual success of all three suppressed models. Check whether each gives exactly one action per observed class. A group affected by numerical variation across batch positions violates the deterministic assumption and must be reported separately. Retain all original judgments. This bound covers deterministic length-only queries. It makes no assertion about a reader seeing the key, a model with side information about request order, or the truth of the dates themselves.

This reads only the original authenticated responses, archived geometry and permitted addresses after closure. No new questions, predictions, model selection or grading. One CPU core, 5 GiB and no swap, at most 45 minutes.
