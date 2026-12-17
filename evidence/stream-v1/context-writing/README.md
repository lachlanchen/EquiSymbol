# Can the writer use the reader's page features?

[Design](protocol.md) · [Reserved sentences](reservation.json) · [Answers from pages](free/) · [Translation and other outputs](tasks/freeze.json) · [Decision](decision.json)

Continuing training increased the number of sentences that ended normally. The evidence that **context itself** improved translation is weaker. With equal additional practice, the shape-only and contextual models were within 0.0012 of one another on all three collections. The contextual model answered 225 of 1,024 document questions correctly against 218 for the original writer and 207 for the local control. Its advantage over the original writer was uncertain. Keep the original weights available.

The two continuations start from the same Guided writer. Shape uses local optical features. Context has access to the reader's interpretation of each mark in the surrounding page. The separate Shared writer is a larger model that supplied training supervision. At inference the three compact models each generate their own glyphs. All replies were recorded before grading. These are tests of the final response with a valid stop.

## Translation in both directions

Each cell gives mean sentence chrF₂ followed by the number of valid endings. An unfinished reply scores zero. The first two panels balance OPUS and FLORES. The separate OPUS comparison uses the next 256 pairs that passed the training and earlier panel checks, with both directions kept together.

| Writer | [Earlier 2,048](tasks/translations.json) | [Further 448](tasks/additional.json) | [New 512](tasks/fresh.json) |
|:--|--:|--:|--:|
| Shared | 0.3047 · 1,907 | 0.3149 · 416 | — |
| Guided | 0.1015 · 1,555 | 0.1011 · 350 | 0.1253 · 427 |
| Shape | 0.1221 · 1,668 | 0.1219 · 374 | 0.1539 · 464 |
| Context | 0.1232 · 1,685 | 0.1208 · 378 | 0.1548 · 473 |

On the new rows the difference between Context and Guided was 0.0295 (paired 95% interval 0.0201 to 0.0390). Context minus Shape was 0.0009 (−0.0066 to 0.0084). The intervals for the same second contrast on the previous two panels were −0.0026 to 0.0048 and −0.0090 to 0.0064. The Context model scored 0.0766 with mismatched references on the new panel. It finished 219/256 English answers and 254/256 Chinese answers, missing the 90% English requirement. It missed the English requirement in both collections on each earlier panel too.

## How much comes from stopping?

A [descriptive decomposition](endings.json) separates the four possible joint end statuses of each sentence. Multiply the mean score difference in each set by its share of the whole panel. These contributions sum to the original difference.

* On 416 new sentences that both Context and Guided finished, scores were 0.1568 and 0.1485. These rows account for 0.0068 of the full 0.0295 gain. Context finished another 57 that Guided missed and failed on 11 that Guided finished.
* On 1,640 earlier sentences that both Context and Shared finished, scores were 0.1487 and 0.3155. This set accounts for 0.1335 of the 0.1814 deficit. On the additional 369 finished by both, scores were 0.1423 and 0.3237.

Whether a sentence finishes depends on the model and the example. These counts cannot predict how either writer would perform under forced stopping. They motivate a [test of retaining every distinct writing layer](../tied-writing/protocol.md).

## Other abilities

The [retention comparison](tasks/retention/result.json) requires no decrease greater than two percentage points against Guided on any row. Counts use exact answers except for the four illustration rows, which require the original combined criterion on the entry and its pictures. The final two rows count exact image responses across original and exchanged placements of the new pictures. The same article or question may occur in multiple conditions.

| Task | Requests | Guided | Shape | Context |
|:--|--:|--:|--:|--:|
| Number questions, English | 640 | 0 | 0 | 2 |
| Number questions, Chinese | 640 | 0 | 0 | 0 |
| MGSM, English | 250 | 3 | 9 | 8 |
| MGSM, Chinese | 250 | 2 | 0 | 0 |
| XQuAD, English | 1,190 | 551 | 532 | 538 |
| XQuAD, Chinese | 1,190 | 192 | 183 | 206 |
| MLQA, English | 512 | 199 | 202 | 205 |
| MLQA, Chinese | 512 | 39 | 29 | 35 |
| Illustrations, original | 1,024 | 477 | 450 | 457 |
| Illustrations, reversed | 1,024 | 480 | 443 | 465 |
| Illustrations, substituted | 1,024 | 477 | 445 | 459 |
| Illustrations, lookup | 1,024 | 83 | 47 | 56 |
| New pictures, English | 464 | 126 | 180 | 185 |
| New pictures, Chinese | 256 | 2 | 1 | 1 |

Context met 13 of the 14 conditions. With a question and access to the illustrated collection, it produced 56 of 1,024 complete responses against 83 for Guided. Shape missed all four illustration conditions. The two-point rule limits loss. A floor of zero in both models passes the rule without establishing ability. The number questions and Chinese questions with new pictures remain particularly difficult.

The [complete decision](decision.json) preserves the original writer. The [terminal figures](free/) and the [timings](tasks/context.json) involve a trained compact writer with 21,222,362 learned parameters, including its camera, contextual reader and readout. The larger training teacher runs separately. No conversational quality or general speed ratio follows from these tests.
