# Reply probability and the cost of searching for an image

Let the number of frames be $T$ and let the current page supply $K$ distinct geometric addresses. At frame $t$, write $b_t$ for blank probability, $w_t$ for the column action, $d_t=b_t+w_t$ and $p_t(j)$ for its other probabilities. Conditional on the input, take independent frame draws from those distributions. Collapse runs and remove blanks as in [CTC](https://www.cs.toronto.edu/~graves/icml_2006.pdf), treating a column action as a blank whenever any address appears. Among paths without an address, distinguish all blanks from paths that requested the column at least once.

The empty path mass starts at $B_0=1$ and the column mass starts at $W_0=0$. For every new frame set

$$B_{t+1}=B_t b_t,\qquad W_{t+1}=W_t d_t+B_t w_t.$$

Their sum after $T$ frames is $\prod_t d_t$. For a nonempty response use ordinary collapsed mass with folded blank probability $d_t$. Add $W_T$ to the response consisting of the whole column in order. This sums the two ways of spelling exactly the same physical sequence, even for a single available item. The model assigns probability $B_T$ to an empty reply. These cases define a normalized distribution over sequences of addresses. Pixel-identical crops at different book locations retain different addresses.

## A trainable likelihood

The [training implementation](../../../research/stream_address_objective.py) evaluates the positive sum for $W_T$ by separating the paths according to the first whole action. This avoids subtracting two very small, almost equal products. For ordinary nonempty replies, swapping probability between blank and whole without changing $d_t$ is unobservable to the training loss. Whole and empty examples break that ambiguity. Training on a more general collection of latent paths can therefore remove some supervision that plain frame training provided. This observation does not predict which loss will transfer better.

## Pruning longer responses

At a named prefix ending in $a$, let $x_t,y_t$ be exact-prefix masses ending in a folded blank and a named event respectively. Let $I_t$ be the first-arrival mass to this prefix at the next frame. The recurrence is

$$x_{t+1}=(x_t+y_t)d_t,\qquad y_{t+1}=I_t+y_t p_t(a).$$

The first-arrival mass sent to child $j$ is $p_t(j)(x_t+y_t\mathbf{1}_{j\ne a})$. A repeat of $a$ at consecutive frames extends the run. The blank term still allows deliberate repetition of the picture. Adding the two recurrences to the sum of outgoing arrivals gives $x_t+y_t+I_t$. Summation over time bounds every completion by the incoming prefix mass. The empty prefix has $x_0=1$, $y_t=0$. All other prefixes have zero initial mass. A response has at most $T$ named events.

The [search](../../../radial/stream_answers.py) scores empty and the complete column, including its second spelling, before pruning. This ensures a low-probability named path to the column cannot hide the winning reply. It also scores a greedy candidate. The queue holds remaining prefix bounds in decreasing order. A leaf can be skipped if the largest bound lies strictly below the best completed score. Every unexamined nonspecial answer then lies under a bounded prefix. Stop and report an unresolved search if the expansion budget expires while a higher score or tie is possible. Equal masses among evaluated answers use lexicographic order on the original addresses.

## Verification scope

The [Lean source](../../../research/formal/StreamAnswers.lean) checks frame balance, finite prefix accounting, depth induction, total mass under grouping, the two special responses, the pruning condition and the ambiguity of ordinary observations. The certificate assumes nonnegative normalized inputs, the stated recurrences, and coverage by the examined leaves and pending prefixes. It concerns exact reals. [Lean 4.12 replay](../theory/answers.json) audits thirteen theorems. The [executable comparisons](../../../tests/test_stream_answers.py) enumerate whole paths on 75 small random cases, check ties, repeated drawings and an alias-changing winner, and differentiate the likelihood against separate explicit path sums. The search uses binary64 and a relative cushion of $10^{-12}$. Its observed agreement with full enumeration is a numerical check.
