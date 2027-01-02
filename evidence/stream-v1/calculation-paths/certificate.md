# When no possible vote can change a calculation strip

An answer can be right for the wrong reason. To preserve that distinction the [reader](../../../equisymbol/calculation_paths/choice.py) chooses a single original strip. The displayed working and final number come from the same trajectory. Even a late vote that gives the same number with cleaner work cannot replace the earlier strip for that number.

## Exact stopping condition

Let $c(z)$ be the number of completed strips supporting value $z$ and $i(z)$ its first position. Invalid strips occupy positions and contribute no votes. Give an unseen value the position just past the prefix. If $w$ is the current winning value and $r$ strips remain, its first strip is fixed precisely when

$$
c(w) \ge c(z)+r+\mathbf 1\{i(z)<i(w)\}
\qquad\text{for every competing value } z.
$$

For rivals already seen, putting every available vote on a single rival gives its greatest possible advantage. If it appeared first, even a tie would change the selected strip. For every new rival the test reduces to $c(w)\ge r$. One test covers all unseen values. If no valid vote has appeared, any valid future strip can still displace the default first strip.

For example, after six of nine paths suppose the valid votes in order are A, B, B, B, B, with one abstention. Three more votes for A would leave a tie at four each. A came first and would win. Put the first B before the first A and the decision for B is already fixed. Keeping only the counts loses this distinction.

The argument is deterministic and assumes each remaining slot is allowed to vote for any rival or abstain. A particular decoder may permit fewer outcomes. It requires neither a calibrated probability nor independence between paths. Every completion that meets the bound selects the same strip address. The strip can still be wrong.

## Reproduction

[CalculationPaths.lean](../../../research/formal/CalculationPaths.lean) proves first-occurrence stability, uniqueness among valid winners, sufficiency against arbitrary tails, necessity from unanimous rival tails, the reduction to observed values and a fresh competitor, persistence, the empty-vote case and identity of the selected address. The [kernel record](kernel.json) covers ten results with Lean 4.12. The [tests](../../../tests/test_calculation_paths.py) independently enumerate small ballots and all their continuations.

```sh
python -m research.check_stream_theory CalculationPaths
python -m pytest -q tests/test_calculation_paths.py
```

[Self-consistency](https://arxiv.org/abs/2203.11171) motivates answer agreement. [Adaptive consistency](https://aclanthology.org/2023.emnlp-main.761/) estimates when the leader is likely to persist. This finite vote asks which prefix forces the exact response for any future votes. The [registered experiment](protocol.md) executes every trajectory, so prefix lengths measure opportunities to avoid sampling. A speed claim requires a separate timing comparison.
