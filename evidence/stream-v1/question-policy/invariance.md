# When can the document safely be left out?

Let a fixed question have two possible reading conventions with relative frequencies $p$ and $1-p$ after reweighting, $0<p<1$. Allow the two occurrences to come with different documents $a$ and $b$. Suppose $q(d)$ is the model's probability of choosing the first convention with document $d$. Then its average negative log likelihood is

$$
L(a,b)=-p\log q(a)-(1-p)\log(1-q(b)).
$$

Consider unrestricted changes of document at this fixed question and class frequency. The smallest worst-case loss is binary entropy $H(p)$. In fact the only predictions with $L(a,b)\le H(p)$ for all pairs are $q(d)=p$ on every admissible document. To see this, choose the same $d$ on both sides. The excess then equals the divergence between Bernoulli laws with parameters $p$ and $q(d)$, which is strictly positive when they differ. Setting $q(d)=p$ attains the bound simultaneously for every pair. There is no need to enumerate the documents or find one with largest loss.

This is a result about **which kind of answer to attempt**. A shift allowed to replace the class-conditional page arbitrarily is strong. If the task depends on the document or the distribution of conventions changes, the result does not justify removing information. In particular, supplying a different page to the answer network should usually change an answer. The [classifier](../../../equisymbol/question_policy.py) imposes document invariance only on its policy score.

For the finite comparison let $a_i,b_i$ count how often a visual question register $i$ occurs under each convention. A deterministic choice based on that question alone gets at most $\sum_i \max(a_i,b_i)$ labels right. Remembering the larger count per register attains this bound. This measures label collisions and grants perfect knowledge of the evaluated labels. Even a high ceiling can coexist with poor prediction on unfamiliar questions. The experiment keys registers by a digest of their ordered visual classes.

Adding past scores breaks this last restriction. The very same final question can give either decision with different prefixes. For a fixed sequence of observed question registers, fixed resets and no new failures, the sum and hence the decision stay unchanged under an arbitrary change of the document features. This statement starts after image acquisition. A reader that changes how it crops the question may change its register.

[Seven statements in Lean](../../../research/formal/QuestionPolicy.lean) cover the minimax argument, the finite ceiling and the sequence conditions. The [kernel record](kernel.json) concerns the mathematics. The numerical tests examine the actual weights. Neither establishes accuracy in an unfamiliar genre.
