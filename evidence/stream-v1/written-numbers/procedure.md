# When the writing determines every step

[Study plan](transport.md) · [Lean](../../../research/formal/WrittenProcedure.lean) · [Kernel record](procedure-kernel.json) · [Exact replay](../../../research/written_numbers/procedure.py) · [Tests](../../../tests/test_written_procedure.py)

Suppose three questions have shown the quantities

| Example | First | Second | Third | What the writer showed |
| --- | ---: | ---: | ---: | --- |
| 1 | 4 | 4 | 2 | `4*2=8` |
| 2 | 6 | 6 | 2 | `6*2=12` |
| 3 | 8 | 8 | 2 | `8*2=16` |

With `10,10,2` the first literal can be either of the first two columns. The second literal could be the third column or the fixed number 2. Every choice gives the same operands and the result 20. With `10,9,2` the first two references disagree. With `10,10,3` the constant and the column disagree. Treat both of these cases as unresolved. Even a later multiplication by zero does not repair a disagreement over a visible operand. The rows here illustrate the test and are separate from the benchmark.

## Exact test

Fix the operations. At each operand, retain **every** source reference compatible with the observed literals across examples. The references can be input columns, earlier intermediate results or a fixed literal. They may be used repeatedly. A row evaluates its operands and either commits an updated state or fails. The state contains the inputs and all earlier results. The observed record includes each row's operands and result.

A finite record is forced if there is at least one compatible reference assignment and **every** compatible assignment runs to completion with that record. Equivalently, at each row, every operand must have at least one compatible reference, all its references must give the same value in the current state, and the row must evaluate successfully.

To see why the local test suffices, take one assignment and change a single reference. Choices at the other sites remain legal. If all assignments give the same record, the changed site must give its recorded value. Conversely, when each operand agrees, the first operation and next state agree for every assignment. Apply the same argument to the remaining rows. This avoids enumerating the product of the numbers of choices.

Lean checks both directions for arbitrary states, value types and partial operations. The proof assumes the choices form a Cartesian product. Coupling them by requiring each input to be used once could make a single change inadmissible. The proof also distinguishes an unavailable operand or an undefined operation from an unambiguous answer. It does not verify the parser, camera or model.

In the implementation, postfix operators retain argument order and unary signs. Fractions use exact arithmetic. One small test considered four values in each of five input positions, with 36 choices of operand references per input. All 1,024 local decisions agreed with the 36,864 explicitly evaluated assignments. A fixed calculation across variants can still be the wrong solution to the story.
