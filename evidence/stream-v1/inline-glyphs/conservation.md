# What changes when a drawn copy competes with a digit?

Consider one hidden state before the next mark. Include stop. Restrict the ordinary vocabulary to the legal actions and normalize. Write $a$ for the probability of the digits that have picture partners on this page, $g$ for the sigmoid of the learned scalar. Other digits have no partner. For a partnered digit with probability $p$, preserving its mass and setting the picture-to-type odds to $g/(1-g)$ force the following allocation.

| Law | Printed digit | Original piece | Any unpaired action of mass $q$ |
|---|---:|---:|---:|
| Split | $(1-g)p$ | $gp$ | $q$ |
| Flat | $(1-g)p/Z$ | $gp/Z$ | $(1-g)q/Z$ |

Here $Z=(1-g)(1-a)+a$. To derive the second row, multiply each Flat weight by $1-g$ before normalization. This leaves the distribution unchanged. It exposes exactly where the original two distributions differ.

For $0<a,g<1$, the Flat probability of stopping falls by the factor $(1-g)/Z$. Both forms of *every* partnered digit rise by $1/Z$. The paired group gains precisely $ga(1-a)/Z$ from the rest. Scores within each group retain their order. A unique Split winner among the partnered actions must also win under Flat. If an unpaired action wins with probability $r$ and the best paired action has Split probability $p'$, a strict change to a paired winner occurs exactly when $(1-g)r < p'$. Equality requires the physical tie rule.

For example, start with one eligible digit of mass 0.4 and a stop of mass 0.6. With $g=0.8$, Split assigns 0.08 to the printed digit, 0.32 to the drawing and 0.6 to stopping. Flat divides weights 0.08, 0.32 and 0.12 by 0.52. The winning action changes from stop to drawing without changing the odds between the two forms of the digit.

The same calculation applies to the probability of a complete *specified* sequence of decisions. For each position $t$, feed back its actual preceding marks, including whether an apparently ordinary digit came from a page. Let $P_F$ and $P_S$ be the Flat and Split probabilities under the same weights. Include the final stop among the unpaired actions. Then

$$
P_F \prod_t Z_t = P_S \prod_{\text{unpaired }t}(1-g_t).
$$

The identity applies even when the hidden state depends on the full earlier stream. It compares the two laws at common weights on a common history. It does not constrain two independently trained weights or two free runs once their feedback differs. Floating-point near ties must be checked in the implementation.

[Lean source](../../../research/formal/InlineMarks.lean) · [Kernel audit](axioms.json) · [Training and assessment](method.md)

Run `python research/check_stream_theory.py InlineMarks` with the same Lean and mathlib revision as the audit. The [runtime tests](../../../tests/test_inline_glyphs.py) also check the actual vocabulary, extreme switch logits, joint gradients, physical ties and separate feedback addresses for visually identical digits.
