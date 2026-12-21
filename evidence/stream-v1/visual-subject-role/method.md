# How much can a question change the balance between two places?

[Experimental design](protocol.md) · [Lean 4](../../../research/formal/SubjectRole.lean) · [Kernel check](proof.json)

A title can be a beautifully printed picture of the wrong character. To test how the reader chooses, we need to vary two things independently. We can ask about the other occurrence, or exchange the two characters on the page. The first edit should move the pointer. The second should leave it where it was.

## A four-way contrast

Give the first position the sign $s=1$, the second $s=-1$. Let $t=1$ for the first arrangement of the two occupants and $t=-1$ after swapping them. On each image take $d_{st}$ to be the log weight of the first position minus that of the second, in the same order even when the second position is correct. The weights can come from two disjoint pools of sites. A shared partition function cancels. Other sites can still win.

The four numbers have the exact expansion
$$
d_{st}=a + s b + t c + st e.
$$
The coefficients are averages after multiplication by $1,s,t,st$ respectively. At fixed $t$, the change $2(b+te)$ between requests is the log cross ratio of the two positions and two requests. In a two-state equilibrium, independent factors multiplying all weights of a site or condition cancel in this ratio. The same algebra works for arbitrary positive weights here. The association is dimensionless. No temperature or physical energy of a neuron is inferred.

A location preference changes $a$. A preference for the character that occupied the first place before the swap changes $c$. Neither changes $b$. The squared coefficients sum to the mean squared log weight difference. Even a positive $b$ can give the wrong answer twice. The **smallest signed margin** obeys

$$
\min_{s,t}s d_{st}= b-\max\{|a+c|-e,\ |a-c|+e\}.
$$

At fixed $t$ the worse request scores $b+te-|a+tc|$. Taking the smaller of these numbers proves the identity. Thus $b$ must exceed a measured penalty, itself at least $|e|$, for every one of the four pairwise decisions to be strictly right. This is necessary for a strict global mode at the target site. It cannot guarantee recognition of a small patch, nor does it prove understanding of the rest of the question. Here the sites are the stride-eight cells containing the two centres. For each image a separate rendering intervention determines the centres without access to the estimated scores.

## A loss for protecting all four directions

Let $p_i$ be the softmax probability of the exact target cell among every site and the rejection outcome in image $i$. For a set of $n$ images define
$$
G=\log\left(n^{-1}\sum_i p_i^{-1}\right).
$$
This is log-mean-exp on the individual cross entropies. Its derivative with respect to one cross entropy is that inverse probability divided by the sum. An example the reader finds hard can draw attention even if its companions are easy. Averaging over groups prevents one very difficult set from taking all of a batch's weight.

Each picture adds at least one to the inverse sum. Each picture with probability at most half adds at least two. Consequently
$$
\#\{i:p_i\le 1/2\}\le n(\exp G-1).
$$
For four pictures, $G<\log(5/4)$ suffices for every correct cell to outweigh the rest of its own page combined. At equality one picture can tie, with probabilities $(1/2,1,1,1)$. This deterministic certificate needs no independence assumption. A perfect site decision can still be displaced by the offset regressor, lose optical contrast or have two names with identical ink. We count all of those outcomes at test time. The Lean results apply to real arithmetic, separately from checks of numerical evaluation.

## Spatial implementation

Use the established image-only location interface, with a monochrome picture sampled at half resolution, no transcript and no boxes. We can mark the target on a training copy by filling its complete compositor cell first with black and then near white, keeping its size and line wrapping constant. The centre of squared difference gives the address. Both markers have nonzero contrast against white paper. Neither marked image reaches the model. A character without a printable opposite is still teachable this way. Simulated damage is applied consistently to both versions and the original.

The local network sees fine strokes at stride eight and coarser context at stride sixteen. The global network additionally allows the latter sites to exchange information by attention. The coordinates refer to the photograph, including its spaces. There is no discrete letter identity inside these layers. Both networks return one continuous point, an optical crop and a confidence of visibility. Only the subsequent alphabet comparison can name the mark. It may refuse it.

Train Group on an equal mixture of $G$ and mean cross entropy, Global and Local on mean cross entropy. All three pay the same extra offset loss. Every gradient step includes eight complete sets of four examples. The models see identical views in identical order. Use AdamW with gradient norm clipped at two. Each of 12 passes uses a seeded permutation, for 18,432 updates per model. Increase the learning rate linearly from zero to 0.0015 over 768 updates and decrease it by a cosine to 0.00005. Use terminal weights, no development selection. The implementation fixes the exact rendering, architecture and seed before training.
