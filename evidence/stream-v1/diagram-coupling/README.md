# Does the reader use the science diagram?

[Study design](protocol.md) · [Images and options](sources.json) · [Three readings](three.md) · [Lean](../../../research/formal/DiagramCoupling.lean) · [Measurements](sealed.json) · [Results](result.json) · [Recount](recount.json)

On [AI2D](https://arxiv.org/abs/1603.07396), the reader returned the right answer strip 2,593 times with the intended diagram and 1,853 times with the next different diagram. Changing the picture alone cost **23.96 percentage points** (paired diagram interval 22.01 to 26.05). The unrelated diagram still allowed 60.01% correct. A right answer on its own gives little evidence about what the reader used.

The model sees two pictures, one diagram and one sheet of questions and choices. It reads a letter of its own making to select one of the four original glyph streams. The primary comparison uses the original option index, even in the 17 cases with repeated options. The first unconstrained choice of mark was legal on 36,942 of 37,056 Ink measurements. The constrained choice uses the four command logits throughout. It does not measure how often the model can explain the answer or give it from memory without options.

## Can a second look replace typed questions?

| Input and measurement | All 3,088 | No complete match, 2,929 | No single option shared either, 2,422 |
| --- | ---: | ---: | ---: |
| Printed once | 2,542 | 2,444 | 2,097 |
| Four readings with fixed row labels | 2,597 | 2,476 | 2,113 |
| Four readings with crossed labels | 2,593 | 2,471 | 2,117 |
| Crossed labels with a different picture | 1,853 | 1,807 | 1,629 |
| Three readings with crossed labels | 2,580 | 2,462 | 2,109 |
| Typed once | 2,600 | 2,483 | 2,116 |

All six use the same [Ink update](../ink-prediction/fit-ink.json) to Qwen3-VL-8B. The 814 distinct decoded diagrams form the resampling units. Intervals are paired 95% percentiles on 10,000 draws for each comparison. The file edition is [fixed here](edition.json). No test picture or question matched our recorded adaptation inputs. The middle column also removes 159 questions whose complete set of alternatives appeared in that training, 13 in the same order. The strict screen removes every question with even one option in common. These exclusions change difficulty. The foundation model's pretraining exposure is unknown.

* One printed reading lost 1.88 points to one typed reading (−2.99 to −0.79). Crossing the labels gained 137 and lost 86 against one printed reading, a difference of 1.65 points (0.68 to 2.64). Against typing the estimate was −0.23 points (−1.23 to 0.78). Similar accuracy here does not establish equivalence.
* The ordinary four readings move the options to the same places while A stays on the first row. Changing the label independently gained 47 and lost 51 against this control (−0.13 points, −0.76 to 0.49). **The crossed procedure missed the decision criterion**. Under the strict overlap screen even the difference from reading once includes zero (0.83 points, −0.04 to 1.75).
* The first printed reading with the original weights, answer training and shuffled training scored 2,540, 2,549 and 2,540 respectively. The corresponding typed figures were 2,601, 2,601 and 2,600. None of the three printed contrasts favours the Ink update with a positive lower limit. This study established diagram dependence in a pretrained reader. It did not establish an advantage from the glyph objective on science questions.

## How much comes from location and labelling?

In four crossed readings each option visits every row and carries each letter once. The exact additive decomposition of the 16 logits per question assigns an average 72.30% of within-sheet squared variation to option identity, 15.62% to letters, 5.27% to row and 6.81% to the remaining contrast. The option component can contain systematic interactions. It is not a causal fraction of reasoning.

The median difference between the leading option and its runner-up was 3.375 logit units. The median range of the remaining contrast was 1.125. On 2,468 questions the gap exceeded the range, which certifies a posteriori that the same option wins for all four possible omissions. The proof also reconstructs the scores for one omission from just three inputs. Omitting sheets 0, 1, 2 and 3 gave 2,516, 2,578, 2,572 and 2,580 correct. The preselected omission of sheet 3 changed 134 decisions (4.34%). Its lower limit against the full four was −1.06 points, below the required −1.00. This calculation supplies no guarantee for an unseen fourth sheet.

## Measurement cost

The [Ink collection](read-ink.json) took 5,216.4 s with one RTX 4090 D (19,002,771,456 bytes peak allocation, 1.471 MJ at the board). This includes the controls and timing checks. On the first request of each of the first 16 diagrams the separate median times were 315 ms for one printed reading, 729 ms for four conventional readings, 742 ms for four crossed readings and 613 ms for three. Sharing the diagram prefix reduces repeated work.

The [cache check](sealed.json) found no differences between shared and individual decisions on those 16 questions for any of the four printed single-read models or either four-read procedure. Individual execution changed one typed answer each for Original, Shuffle and Ink and one alternative reconstruction with sheet 0 omitted for Ink. All laboratory scores retain the original decisions. The independent implementation reproduced 71,024 entries, all four sets of 26 contrasts and the decomposition with exact integer arithmetic. See [Original](read-original.json), [Answer](read-answer.json) and [Shuffle](read-shuffle.json) for the other model runs.
