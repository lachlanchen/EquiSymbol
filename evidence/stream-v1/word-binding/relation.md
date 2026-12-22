# Which mark can change a reading?

[Trial](protocol.md) · [Lean 4.12](../../../research/formal/WordBinding.lean) · [Axiom audit](proof.json)

A question may mention a place on a sign and ask for the letter next to it. A photo can present several possible readings of the place. Choosing one early can lose the word that resolves the question. We can sum over possible *assignments* without listing all combinations.

## Weight of an answer

Fix the visual features. Let $i$ be a possible reply in its original ink, $b_i>0$ its base weight, $r$ a role, and $j$ a visible site. Each role can instead remain empty, with weight one. Give an occupied site activity $a_{rj}\ge 0$ and a learned interaction $E_{rij}$ with that answer. Define

$$
 w_{rij}=a_{rj}\exp(E_{rij}),\qquad
 w_{ri\emptyset}=1,\qquad
 U_i=b_i\sum_{f:R\to S}\prod_r w_{ri f(r)}
     =b_i\prod_r\sum_{j\in S}w_{rij}.
$$

A role is one set of alternatives. Different roles can bind the same site. The factorisation assumes independence **given the candidate and fixed features**. Sites can be arbitrarily dependent in the image. With four roles, 96 marks and the empty state this identity reduces 88,529,281 assignments per candidate to four sums of 97 weights. That counts latent combinations, not measured operations or speed. The choice has probability $U_i/\sum_k U_k$. Theorems marginal, mass_pos and choice_total justify the operations.

For numerical work we divide each role by the sum of its activities, including the empty unit. The denominator is constant across candidates (gauge). Write $\pi$ for these normalised activities, $E_{\emptyset}=0$. The log factor is $\log\sum_j\pi_j\exp E_{ij}$. The Mean control uses $\sum_j\pi_j E_{ij}$. By concentration the first is at least the second. The **difference varies by answer**. For equal site weights, factors $(3,3)$ beat $(1,8)$ under the geometric mean. Their arithmetic means reverse the decision (two_site_reversal). This is a distinction a matched experiment can test.

## An exact intervention without another image pass

Conditioned on reply $i$, occupancy is $p_{rij}=w_{rij}/\sum_t w_{rit}$. Multiplying activities by any nonnegative $d_{rj}$ multiplies the weight of $i$ by $\prod_r\sum_j p_{rij}d_{rj}$ (reweight). Remove site $s$ as context for all roles, while leaving every candidate eligible. Its survival factor is

$$
 D_i(s)=\prod_r(1-p_{ris}),\qquad
 P'(i)=\frac{P(i)D_i(s)}{\sum_k P(k)D_k(s)}.
$$

This uses deplete and choice_edit. If the strongest competitor originally had weight $V$ and the chosen answer has weight $U$, then $V<U D_i(s)$ suffices to preserve the reply. Even $V<U(1-\sum_r p_{ris})$ suffices (loss_bound, certify and winner_stable). Use strict inequalities. Theorems concern real numbers, so near ties need separate numerical treatment.

The intervention acts inside the final layer. Erasing ink from a photograph can change detection, text segmentation, every feature and the candidate set. This calculation does not predict the outcome of such a physical edit.

## Source of the model

Statistical mechanics sums weights of microstates. [Site occupancy models](https://pmc.ncbi.nlm.nih.gov/articles/PMC3482385/) give a related calculation for reversible binding. Here an unoccupied site prevents forcing unseen evidence and the contact factors represent spatial support or competition between glyphs. This is a mathematical design choice. The equations give no evidence about the physiology of reading, the quality of the estimated energies or the correctness of an answer.
