# Do page links make the right pair unique?

[Design](indistinguishability.md) · [Counts](separation.json) · [Fitted readers](training.md) · [Recount](../../../research/reading_across_pages/separation.py)

The two readers chose a pair of documents out of every possible pair for each question. Individual saw each document's relation to the question. Linked also saw the directed evidence between the two pages. The published training inputs contain 3,425,100 unordered pairs across 76,502 questions.

Suppose a labelled pair and *k* − 1 rivals have exactly the same measurements up to reversal. Every symmetric score gives them equal weight. Their combined probability is at most one, so the labelled pair has probability at most 1/*k* and its loss in nats is at least ln *k*. This argument uses equality of the inputs and applies before fitting. On these data we counted ties after fitting too, including any disagreement between exact symmetry and the floating-point scores.

| Measurement on training questions | Individual | Linked |
| --- | ---: | ---: |
| Label has an indistinguishable rival | 12 | 5 |
| Mean loss floor in nats | 0.000155 | 0.000051 |
| Mean observed loss in nats | 0.49418 | 0.16556 |
| Strictly first | 64,775 | 72,557 |
| First including ties | 64,778 | 72,558 |
| First under the actual tie rule | 64,776 | 72,557 |
| Repeated pair evaluations | 2,196 | 778 |

On the seven questions where links removed the last indistinguishable rival, each fitted reader got one right. All **8,520 gains and 739 losses** came on the 76,490 questions whose label was already distinguishable without links. This suggests that a useful role for the links is making a relation easier to learn. The training result cannot establish transfer to new questions.

We checked every equivalent score and found no disagreement and no violation of the loss floor. The target multiplicities recover both average floors independently. In a separate construction on directed cycles of 4 to 16 pages, changing the links alone moves the answer. A fixed set of network weights identified all 104 constructed pairs with a minimum margin of one. This construction establishes representability only.

Grouping all duplicate evaluations in the linked reader would save at most 0.023% of the pair scores. We kept the simpler exhaustive calculation. The census ran in 24.86 seconds on one CPU with a 3.53 GiB peak and zero swap. It used no development labels or predictions.
