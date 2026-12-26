# Writing two answers about one photograph

[MTVQA](https://aclanthology.org/2025.findings-acl.404/) asks about visible details in nine languages. An answer can be a plausible reading of a sign yet refer to the wrong part of it. The [experiment](protocol.md) compares learning the answers with also teaching which of two questions goes with which answer. We assessed the complete replies the model wrote without seeing any alternatives.

**Ordinary answer training helped.** Across 6,778 test questions, it corrected 132 errors and introduced 70. Weighting the languages equally, the change was +1.145 percentage points (95% interval +0.702 to +1.618). The additional assignment loss showed no clear advantage.

## When the question is also an image

Ink is the starting visual reader. Answer fits the complete replies. Index and Paint add the same assignment penalty to that fit. Index uses the first distinguishing actions. Paint sums the probabilities of the paths drawing each distinguishing mark. All three updates have 81,920 coefficients each. They depend on the same Ink weights and Qwen3-VL backbone.

| Language | Questions | Ink | Answer | Index | Paint |
|---|---:|---:|---:|---:|---:|
| Arabic | 703 | 64 | 84 | 80 | 84 |
| German | 1,048 | 342 | 340 | 342 | 343 |
| French | 886 | 343 | 350 | 349 | 348 |
| Italian | 884 | 268 | 273 | 273 | 272 |
| Japanese | 828 | 153 | 158 | 158 | 159 |
| Korean | 558 | 149 | 149 | 148 | 150 |
| Russian | 756 | 63 | 67 | 65 | 68 |
| Thai | 231 | 4 | 12 | 11 | 11 |
| Vietnamese | 884 | 298 | 313 | 313 | 311 |
| Complete matches | 6,778 | 1,684 | 1,746 | 1,739 | 1,746 |
| Mean of language rates | 9 | 22.19% | 23.34% | 23.18% | 23.31% |

A match requires a natural stop, physical readback, complete display and matching words after Unicode NFKC, case folding and whitespace normalization. The unmodified strings matched 1,299, 1,511, 1,498 and 1,501 times respectively. The [grading rule](scoring.md) retains capped and unrenderable responses in the denominator. These figures measure exact answers with this interface and scoring rule.

Paint changed 385 visible responses relative to Answer. Sixteen changes gained credit and sixteen lost it. The difference relative to Answer was −0.031 points (−0.210 to +0.136) and relative to Index was +0.121 (−0.018 to +0.266). During [training](training.md) the two definitions of a distinguishing mark gave opposite preferences on 91 of 2,961 teaching pairs.

## Does the photograph matter?

Of 1,638 photographs selected for two questions, the numbers with **both** replies correct were 175 for Ink, 186 for Answer, 183 for Index and 183 for Paint. Restricting the comparison to 1,598 pairs with different first references gave 167, 177, 175 and 175. The full paired difference between Paint and Ink was +0.416 points (−0.236 to +1.066). Paint missed the registered criteria.

| Same 1,015 requests | Ink | Paint |
|---|---:|---:|
| Printed question | 259 | 261 |
| Typed question | 273 | 279 |
| Printed question, exchanged photograph | — | 59 |

Keeping the photograph raised Paint's score by 19.416 points (16.930 to 21.917) relative to the exchange. Typing the question raised it by 1.956 points (0.503 to 3.400) relative to the printed question. Image dependence and reliable reading of both details remain distinct tests.

## Scope and checks

We excluded all 37 shared train and test photographs from fitting. The training questions still shared wording with 1,297 test requests. Pretraining exposure is unknown. The intervals use 10,000 paired draws of photographs within language for a single training order. [Counts by photograph](vectors.json) preserve the paired observations without publishing the text. The [source distribution](https://huggingface.co/datasets/ByteDance/MTVQA/tree/7cdca63ec6cd71cdd0b52f79fc3176bb9ce36a9) is CC BY-NC 4.0. These fitted weights, photographs and replies remain local for noncommercial research.

[Generation](write.json) took 10,445.7 seconds on one RTX 4090 D across the seven conditions. The whole-board counter advanced by 2,777.5 kJ. The 30,157 replies used 313,087 actions. Byte fragments occurred in 1,865 replies. Six replies contained a total of twelve unidentified display cells. All inputs entered the experiment. [Fresh-process checks](repeat.json) reproduced the first batch of each condition. The [independent recount](recount.json) verified every packet and reproduced all 480 intervals from the [sealed responses](sealed.json).

[Full measurements](result.json) · [Cost and training](training.md) · [Proof](theory.md) · [Implementation](../../../research/question_contrast/)
