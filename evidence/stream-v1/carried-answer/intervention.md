# Which fact moves with the first reply?

In 13 of 96 pairs of pictured problems, the reader extracted both initial facts and switched both final answers to the other problem’s fact when the two replies were exchanged. The initial reader did this on no pictured pair.

[Main results](README.md) · [Before generation](crossing.md) · [Camera check](reading-changes.md) · [Probability model and Lean](law.md) · [Counts](crossing.json) · [Analysis](../../../research/carried_answer/crossing.py)

## Two questions on the same page

On the same second page, answer each original question twice. Insert the first reply that the reader itself gave, then do the same with the other question’s reply. All inserted strips are model outputs. The two final facts are distinct. An exchanged reply that names the donor's fact is wrong for the original question.

| 96 pairs | Both A | Both finals | All four | All calls | Follow strip | Follow question | Strict |
|---|---:|---:|---:|---:|---:|---:|---:|
| Print · Carry | 53 | 28 | 18 | 96 | 14 | 0 | 13 |
| Print · Initial | 1 | 5 | 0 | 54 | 0 | 2 | 0 |
| Typed · Carry | 63 | 29 | 20 | 96 | 16 | 0 | 15 |
| Typed · Initial | 3 | 6 | 1 | 51 | 1 | 2 | 1 |

Both A and Both finals count pairs where both first or both ordinary final answers respectively are correct. All four requires both. All calls requires four completed second calls, allowing refusals. Follow strip requires the four final outputs to match the fact belonging to the inserted strip’s original problem. Follow question requires each question’s own fact under both insertions. Strict requires Follow strip plus two correct A replies.

| Strict change | Wins | Losses | Difference (pp) | 95% interval (pp) |
|---|---:|---:|---:|---:|
| Print | 13 | 0 | 13.54 | 7.29 to 20.83 |
| Typed | 14 | 0 | 14.58 | 8.33 to 21.88 |

Intervals resample the 96 whole pairs 10,000 times with PCG64 seed 30270425. The comparison is descriptive. It played no part in model selection.

Of the 53 pairs with both intermediate replies correct, only 18 also had both ordinary final answers correct. Thirteen of those 18 passed the full intervention. The 13.54 percentage point gain over the earlier reader has a paired 95% interval of 7.29 to 20.83 points.

## What happened to the original answer?

| 192 questions | A hit | Final hit | Kept | To donor | Any donor | Donor if both calls | Declined before / after | Blocked before / after | Other before / after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Print · Carry | 138 | 99 | 22 | 46 | 84 | 84 | 0 / 0 | 0 / 0 | 84 / 80 |
| Print · Initial | 13 | 31 | 16 | 2 | 15 | 12 | 38 / 41 | 52 / 52 | 65 / 63 |
| Typed · Carry | 149 | 103 | 23 | 49 | 86 | 86 | 0 / 0 | 0 / 0 | 83 / 78 |
| Typed · Initial | 17 | 33 | 15 | 4 | 18 | 14 | 38 / 37 | 51 / 51 | 63 / 61 |

Kept and To donor divide some of the originally correct answers into those still correct and those naming the other fact. Any donor includes donor hits after an initially wrong answer. The next column restricts this count to complete transfers. Other denotes a visible answer that names neither target. Before and after mean ordinary and exchanged. All columns give counts.

## Information in the visible output

| Question and page fixed | Any change | Both calls | Changed proposal | Packet changes | Bits | Class changes | Bits | Correct to donor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Print · Carry | 150 | 192 | 0 | 150 | 0.781 | 118 | 0.615 | 46 |
| Print · Initial | 85 | 108 | 0 | 46 | 0.426 | 19 | 0.176 | 2 |
| Typed · Carry | 151 | 192 | 0 | 151 | 0.786 | 118 | 0.615 | 49 |
| Typed · Initial | 101 | 102 | 0 | 48 | 0.471 | 24 | 0.235 | 4 |

Any change includes a missing reply. For the remaining columns each original question must have received its two strips. Changed proposal counts different suggested readings of unchanged paper. A packet observation includes all the visible marks, with a separate outcome for refusal. The class is one of the two facts or neither. Under two equally likely interventions the mean number of bits equals the fraction of completed questions that give different observations. This measures recoverability of the choice of strip given the question and the possible outputs.

Inserting the other strip changed 150 of 192 printed replies. Only 46 changed from the right fact to the donor’s fact. Mapping packets to the two fact classes and a third residual class kept 118 changes. The suggested reading of the destination page itself never changed, so the effect came after its marks were proposed. We used the saved calls from the first experiment throughout.

## The same name can recur

| Question group | Problems | A hit | Both hits | Final | Swap | Direct | Correct to donor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Print · Carry |  |  |  |  |  |  |  |
| Name in paragraph | 150 | 110 | 67 | 79 | 22 | 67 | 35 |
| Name absent there | 42 | 28 | 16 | 20 | 6 | 16 | 11 |
| Name on B | 150 | 110 | 67 | 79 | 22 | 67 | 35 |
| Name absent on B | 42 | 28 | 16 | 20 | 6 | 16 | 11 |
| Compositional | 148 | 118 | 70 | 80 | 20 | 68 | 38 |
| Inference | 44 | 20 | 13 | 19 | 8 | 15 | 8 |
| First paragraph | 96 | 68 | 41 | 50 | 7 | 33 | 26 |
| Second paragraph | 96 | 70 | 42 | 49 | 21 | 50 | 20 |
| Print · Initial |  |  |  |  |  |  |  |
| Name in paragraph | 150 | 11 | 5 | 24 | 19 | 18 | 1 |
| Name absent there | 42 | 2 | 1 | 7 | 2 | 5 | 1 |
| Name on B | 150 | 11 | 5 | 24 | 19 | 18 | 1 |
| Name absent on B | 42 | 2 | 1 | 7 | 2 | 5 | 1 |
| Compositional | 148 | 8 | 5 | 24 | 16 | 21 | 2 |
| Inference | 44 | 5 | 1 | 7 | 5 | 2 | 0 |
| First paragraph | 96 | 7 | 3 | 18 | 9 | 12 | 0 |
| Second paragraph | 96 | 6 | 3 | 13 | 12 | 11 | 2 |
| Typed · Carry |  |  |  |  |  |  |  |
| Name in paragraph | 150 | 119 | 72 | 82 | 22 | 64 | 37 |
| Name absent there | 42 | 30 | 17 | 21 | 6 | 17 | 12 |
| Name on B | 150 | 119 | 72 | 82 | 22 | 64 | 37 |
| Name absent on B | 42 | 30 | 17 | 21 | 6 | 17 | 12 |
| Compositional | 148 | 127 | 74 | 83 | 20 | 67 | 40 |
| Inference | 44 | 22 | 15 | 20 | 8 | 14 | 9 |
| First paragraph | 96 | 75 | 43 | 51 | 8 | 36 | 26 |
| Second paragraph | 96 | 74 | 46 | 52 | 20 | 45 | 23 |
| Typed · Initial |  |  |  |  |  |  |  |
| Name in paragraph | 150 | 14 | 7 | 26 | 21 | 19 | 3 |
| Name absent there | 42 | 3 | 1 | 7 | 4 | 5 | 1 |
| Name on B | 150 | 14 | 7 | 26 | 21 | 19 | 3 |
| Name absent on B | 42 | 3 | 1 | 7 | 4 | 5 | 1 |
| Compositional | 148 | 10 | 7 | 27 | 20 | 22 | 4 |
| Inference | 44 | 7 | 1 | 6 | 5 | 2 | 0 |
| First paragraph | 96 | 8 | 4 | 17 | 12 | 14 | 1 |
| Second paragraph | 96 | 9 | 4 | 16 | 13 | 10 | 3 |

Paragraph means the second paragraph in the intended reasoning chain, at its actual position on B. The name comparisons use literal strings in the original source after whitespace conversion. A spelling variation is enough to count as absent. Each row group divides the same 192 questions in four ways. In the Swap column, a hit means the original recipient’s answer is correct despite receiving the other strip.

The connecting name occurs in the intended passage on B for 150 of the 192 questions. In the 42 remaining cases a literal spelling match was unavailable. Eleven of those 42 still switched from the correct to the donor answer. The donor name, page position, question cues and spelling variants remain possible explanations. The result tests what a visible intervention transmits on this fixed set.
