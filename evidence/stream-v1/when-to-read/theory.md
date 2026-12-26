# What two assignments of a visible label can identify

[Protocol](protocol.md) · [Decision layer](../../../equisymbol/visual_dialogue/reference_action.py) · [Lean source](../../../research/formal/ReferenceAction.lean) · [Kernel audit](proof.json)

Suppose the A minus B logit differences from the two assignments are

$$x=t+b+u,\qquad y=-t+b+v.$$

Here $t$ is a latent preference for opening an illustrated reference, $b$ is a shared preference for the first position or glyph, and $u,v$ absorb all other effects of order. The bias can change arbitrarily from one photograph to the next. On a single presentation, any value of $t$ is compatible with the observation even if $u=0$.

Suppose only that $|u|\le a$ and $|v|\le c$. All compatible preferences, including the endpoints, form the interval

$$\left[m-r, m+r\right],\qquad m=(x-y)/2,\qquad r=(a+c)/2.$$

Subtracting the observations proves containment. Conversely for a proposed $t$ in this interval, let $d=x-y-2t$. If $d+c\le a$, set $(u,v)=(d+c,c)$. Otherwise set $(u,v)=(a,a-d)$. Both choices lie in range and solve the two equations with $b=x-t-u$. Thus $m$ is the unique estimator with the smallest possible worst absolute error $r$ for those two observations. Any other choice increases the distance to at least one attainable endpoint.

With an exact tie sent to ordinary generation, every compatible preference opens the book precisely when $m>r$. Every compatible preference stays with ordinary generation precisely when $m\le-r$. This explains both the sign and the units of the margin shown with the decision. The implementation exposes the four actual logits, the decision time, the margin, and the returned A or B ink. Users can override the choice by selecting a reading mode.

The experiment uses the sign of $m$. It does not assume known error bounds. Under unrestricted order effects **any** $t$ could give the observed scores, even with both orders available. Nor is a stable preference evidence that the reference contains the requested material or that the model will give a true explanation. The ten Lean declarations establish these claims about the observation model. Empirical work is still required to test the choice and the downstream answer.
