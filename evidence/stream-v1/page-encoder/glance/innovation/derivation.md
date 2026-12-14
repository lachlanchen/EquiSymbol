# What does the extra channel measure?

Use a column $v$ of the 16 learned values. Append 16 identity rows with zero responses to the question’s key matrix. Write $X,y$ for this augmented system. The squared residual is then exactly ridge loss with unit penalty. The fit $w$ satisfies $X^\top(Xw-y)=0$. For a candidate key $k$, solve $X^\top X g=k$. These systems have unique solutions because the identity rows give full column rank even for one mark.

Suppose the candidate’s value is $v$ and put $r=v-k^\top w$, $h=k^\top g=\|Xg\|^2$ and $a=r/(1+h)$. For *any* replacement coefficient vector $u$,

$$
\begin{aligned}
\|Xu-y\|^2 + (k^\top u-v)^2
={}&\|Xw-y\|^2+\frac{r^2}{1+h}\\
 &+\|X(u-w)-aXg\|^2
 +(k^\top(u-w)-ah)^2.
\end{aligned}
$$

The normal equations cancel the first cross term. The identity $(X(u-w))^\top Xg=k^\top(u-w)$ cancels the others. Both remaining squares vanish at $u=w+ag$. Thus the best fit costs exactly $r^2/(1+h)$ more after appending this candidate. The 16 entries of the squared channel are these increments for separate value columns. The same calculation reuses a single 16 by 16 system for every candidate. With key size $d$, $q$ question cells and $n$ passage cells the additional regression requires $O((q+n)d^2+d^3)$ work. The surrounding encoder still uses attention.

[Lean source](../../../../../research/formal/StreamQuestionInnovation.lean) and [kernel record](../../../theory/question_innovation.json) cover the gap identity, attainment and nonnegative leverage under the two normal-equation hypotheses. The [numerical comparison](../../../../../tests/test_stream_question_innovation.py) instead appends the actual row and refits by singular value decomposition. A repeated key, three orthogonal keys, zeros, question permutations, new values in another passage cell and the reverse derivatives have separate checks. These tests distinguish the exact algebra from floating-point calculations on a device.

The residual head starts with zero contribution. It adds 19,200 learned parameters to the 381,666 in the shared reader. A scalar comparison has exactly the same size. Observations here are learned features of the already contextualized page. Replacing a **pixel** may change the keys and values of every position. The derivation gives no guarantee on which answer the reader will choose.
