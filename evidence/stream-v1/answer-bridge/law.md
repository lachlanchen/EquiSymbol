# What can one answer convey to the next page?

[Design](protocol.md) · [Lean source](../../../research/formal/AnswerBridge.lean) · [Kernel check](kernel.json) · [Ink interface](../../../equisymbol/linked_question.py) · [Paired training](../../../research/answer_bridge/learning.py)

In a two-step reading, the second question has a place for one strip of marks. It is possible to keep **every** mark in this strip while conveying **no** useful information to the next reader. Two distinct effects explain why. The first reading may give the same marks for different questions. Alternatively, the second reader may be insensitive to a change in the inserted marks. A control exchanges the actual strips between two questions.

## A lossless boundary

Let $L,R$ be the marks of the start and end of a question. Write $S(x)=L \mathbin{+\!+} x \mathbin{+\!+} R$, with concatenation in reading order. For fixed $L,R$, $S$ is injective. Dropping $|L|$ marks and taking $|x|$ recovers $x$. These statements include any height, width or pixel pattern used as one mark. The implementation rejects empty insertions and joined questions longer than 256 marks. It strips labels and verifies a complete packet round trip against the physical cells.

This gives a check on the interface. A camera can merge shapes before this step. A projection after it can also identify distinct inputs. Neither requires a defect in the packet.

## A sharp bound on the effect of exchanging strips

Fix a recipient page, both parts of the question and its scoring rule. Suppose $p,q$ distribute the two possible sources' replies over a finite set of strips, with a separate failure symbol whenever a read can fail. Let $k(x)$ be the probability that the next answer earns credit given $x$. Require that $x$ be the only route by which the two sources differ at the second reading. If $k$ lies in an interval of width $w$,

$$
\left|\sum_x p(x)k(x)-\sum_x q(x)k(x)\right|
\ \le\ w \,\frac12 \sum_x |p(x)-q(x)|.
$$

For positive width, subtract the lower endpoint and divide by $w$. On this unit interval the best contrast keeps exactly the terms where $p(x)>q(x)$. Equal total mass gives the factor of one half. The indicator of that set attains the bound for unrestricted responses of unit width. A constant response gives zero immediately. These are the contraction and variational characterisation of total variation, specialised to an intermediate answer. The proof uses finite sums over arbitrary marks.

Two distinct deterministic outputs already have total variation one. That alone predicts no benefit. The useful quantity is the *observed change in correct answers* when the second reader receives the other strip. The fixed recipient matters. A difference between two unrelated pages does not measure that change.

## What the extra training loss can and cannot guarantee

For two questions on a shared page, let $a,b$ denote the first row's masses on answers 1 and 2, and $c,d$ the second row's. Each mass sums compatible quotation routes. Conditional on choosing one of the two permutations, independent draws give the matched assignment probability $ad/(ad+bc)$. With positive masses, this exceeds one half exactly when $ad>bc$. In log space the signed contrast is

$$
\Delta=\log a + \log d - \log b - \log c.
$$

A question-specific offset added to a row, or an answer-specific offset added to a column, cancels. The training penalty is $\log(1+\exp(-\Delta))$. The implementation keeps the ordinary supervised loss because a conditional assignment can look excellent even when both free answers fail.

In each row, assign $1/4$ to the intended answer, $\varepsilon/16$ to the other labelled answer and the remaining mass to a third answer. For every $0<\varepsilon\le1$, the third answer is the unique free mode in both rows. Yet the conditional probability of the correct assignment exceeds $1-\varepsilon$. The last theorem verifies this entire family of counterexamples. Evaluation therefore asks for both answers without giving the reader the alternatives. No probability bound here establishes a gain in accuracy.
