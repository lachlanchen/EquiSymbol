# Path independence of a visual reading

[Study](protocol.md) · [Lean source](../../../research/formal/IdiomPaths.lean) · [Lean 4.12 audit](proof.json)

Suppose four indistinct characters are visible in print. We want to compare the support for two different four-character readings. A model that predicts one character from all the others can help, even if it has no probability head for complete idioms.

### What a single change measures

Let $x$ be a row of marks, $T_i x$ the same row after filling site $i$ with the candidate mark. Define the work of an edit in natural log units,

$$
a_i(x) = \log q_i((T_i x)_i \mid x_{-i})-\log q_i(x_i\mid x_{-i}).
$$

No normaliser need be calculated. Subtract the old logit from the new logit. If $q$ consists of conditionals of a common positive field with weight $w$, then $a_i(x)=\log w(T_i x)-\log w(x)$. Summing edits cancels all intermediate weights, as in the calculation of a free energy difference. In a chemical reaction cycle, the equivalent idealisation is detailed balance. These are mathematical analogies. A neural reader need not obey them.

### When can order be ignored?

For fixed target marks on distinct sites, the edits commute. The test for all reveal orders is local. For every state $x$ and pair of sites $i,j$, calculate

$$
D_{ij}(x) = a_i(x)+a_j(T_i x) - a_j(x) - a_i(T_j x).
$$

**The sum is the same in all permutations of every list of edits, starting at any state, if and only if every $D_{ij}(x)$ vanishes.** The necessity takes two moves. The sufficiency follows by swapping adjacent moves. Their shared prefix gives the state where the difference is measured. Their suffix starts at the same state in both orders. Lean proves the equivalence as `perm_iff`. This establishes order invariance for these moves, without asserting a general representation as a compatible joint law.

Conversely, if forward and reverse orders have scores $L,R$ between the same endpoints, any description by a single log weight errs on at least one path by at least $|L-R|/2$. A discrepancy is informative. Agreement of those two orders alone need not establish flatness.

### Why only the two extreme readings are needed

In our reader the left eye at position $i$ sees only marks before $i$. The right eye sees only marks after $i$. During forward filling the left has exactly the context of the fully proposed answer, the right exactly that of the original open row. We can take these two states from separate passes. During reverse filling their roles exchange. The `splice` theorem holds for any two such encoders and any joining function, even a nonlinear one. The site in question is absent from both views. It must be absent at every layer. Ordinary bidirectional attention followed by removal of one vector would not justify this computation.

With ten alternatives and four slots, eight literal edits per alternative require 80 field evaluations. The same contextual path scores require eleven in the two-direction reader. Candidate readings without nearby words require another such comparison and can be shared between blanks in the same group. Head projection, image conversion, copying and reductions must be timed separately before interpreting the ratio.

### Why subtract the isolated score?

Write $a,b$ for full and open weights in the current context and $c,d$ for their counterparts on a field with blank surroundings. Under the common-law hypotheses,

$$
\log(a/b)-\log(c/d)=\log(a/c)-\log(b/d).
$$

The second term on the right is the same for all options in the same request. The first rewards how much more plausible the phrase is in this context than in isolation. The isolated distribution need not equal a marginal over natural contexts. Neither the centred path sum nor a masked pseudo-log-likelihood is automatically the probability of an answer.

If the two paths for each condition approximate its true log-weight change within $\epsilon$, their averaged, centred score has error at most $2\epsilon$. A gap larger than $4\epsilon$ protects the winning option. The path discrepancy supplies a **lower** bound on one error, insufficient on its own to certify this upper bound. The numerical study checks arithmetic agreement separately from the empirical success of the decision.
