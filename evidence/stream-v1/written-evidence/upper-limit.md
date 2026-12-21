# What a reader loses by holding its gaze fixed

[The model and evaluation](protocol.md) · [Partition study](partitions.md) · [Lean 4.12 derivation](../../../research/formal/WrittenEvidence.lean) · [Checked declarations](proof.json)

An answer can move across several words, cross a line break or spell the same word twice. A single rectangle may still cover the answer, but a single **distribution over cells** can fail to describe all the individual writing decisions. How much signal can the training objective assign to this movement?

## A measurement on printed paragraphs

We divided the very same 3,472 training pages into progressively finer groups. Each group may choose its best possible probability distribution over the image. All writing positions in that group share the distribution. We gave equal weight to each page, both questions on it, and the typed and photographed versions of each question. Content positions divide the weight of a presentation equally. This covers 94,316 decisions before the final stops.

| One distribution for each | English location / feature | Chinese location / feature | All location / feature | Share of initial joint cost removed at this step |
|---|---:|---:|---:|---:|
| Page | 1.7581 / 0.4708 | 2.1642 / 0.5107 | 1.9612 / 0.4908 | — |
| Question on this page | 1.0663 / 0.2453 | 1.4745 / 0.3345 | 1.2704 / 0.2899 | 36.37% |
| Distinct answer piece within a question | 0.0349 / 0.0089 | 0.0674 / 0.0145 | 0.0512 / 0.0117 | 61.07% |
| Occurrence of that piece | 0 / 0 | 0 / 0 | 0 / 0 | 2.56% |

Location is in nats. Feature error is a squared distance per coordinate. The last column uses their sum with the training weights. With no access to the answer there is no justification for expecting these reductions. In particular, two writing positions can be distinguished by their position alone before the writer has learned anything about their content.

The larger of the two post-question reductions comes from distinguishing which piece to write. That accounts for 56.88% of the initial joint cost on the English pages and 64.57% on the Chinese pages. Repeated pieces still matter. Counting the two presentations only once, 6,077 of 47,158 positions belonged to a piece used more than once in the same answer. These were spread over 532 English and 1,112 Chinese questions, among 3,472 questions in each language.

The [page records](partitions.jsonl.gz) include all zero gains. The [numerical check](partitions.json) recovered the loss reductions from distances between successive group means to within 2.23 × 10⁻¹⁵ on every page. Normalizing the stored address weights changed the inputs by at most 2.98 × 10⁻⁸. The check took 90.2 seconds on one core with no GPU or swap. An initial reader compared a bank digest to the digest of the trained quotation predictor and stopped before loading any pages. The completed check uses the original projection named in the same frozen prefix.

## Why the mean distribution is the right baseline

Let \(t_a\) be the target over cells at decision \(a\), and \(x_i\) the frozen feature vector of cell \(i\) on one fixed page. All target and predicted distributions in the following identities are normalized. The loss is

\[
 L(t,p)=D_{\rm KL}(t\Vert p)+r\|\mu(t)-\mu(p)\|^2,\qquad
 \mu(t)=\sum_i t_i x_i .
\]

The address control uses \(r=0\). The joint model uses \(r=1/2048\). The logarithm is natural. A prediction must give positive probability to every cell with positive target mass. Other cells can have zero mass. The only clamp in the log target is independent of the prediction, so it cancels in a difference between predictions.

Suppose a group of positions share one prediction. Normalize their nonnegative weights \(w_a\) within this group and let \(m=\sum_a w_a t_a\). For any permissible \(p\),

\[
 \sum_a w_a L(t_a,p)=\sum_a w_a L(t_a,m)+L(m,p).
\]

In the log term the only dependence on \(p\) is through \(-\sum_i m_i\log p_i\). For feature error expand the square about \(\mu(m)\). The cross term vanishes because \(\sum_a w_a(\mu(t_a)-\mu(m))=0\). The last loss is nonnegative and is strictly positive when \(p\ne m\), even if two cells have identical feature vectors. Thus the two losses have exactly the same unrestricted optimum. A softmax with finite logits cannot output literal zeros. The closed-simplex optimum gives a lower bound for such a model, and bounds on logit scale can make the inequality strict.

## What a refinement can add

Given subgroups \(g\) with masses \(v_g\) and means \(m_g\), a table that can distinguish the subgroups saves exactly

\[
 \sum_g v_g L(m_g,m).
\]

The gain is positive precisely when a positive-weight subgroup has a different mean cell law. The feature contribution can vanish even then. For example, two different images of the same letter at different locations could have the same feature vector. Location loss would still favour a distinction.

The Lean development proves the cell inequality on the support, strict optimality, the two identities and the strict criterion. It uses the positive-mass groups for the criterion. It permits different sizes through zero weights within a group. The code checks the two components separately over the genuine training pages.

A subsequent deterministic state can expose a distinction that was expensive for a small reader to compute from its earlier state. It cannot give an unrestricted deterministic system information beyond its complete input and state. The partitions below the question level use the **teacher's** answer and so are upper limits on the savings from those distinctions. No label or answer position is supplied to a reader at test time. The location-only comparison in the [training study](protocol.md) tests whether the auxiliary feature target helps in practice.
