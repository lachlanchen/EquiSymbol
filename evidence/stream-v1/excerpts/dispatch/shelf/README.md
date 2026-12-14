# Letting a retrieved entry inform the reply

On 320 reworded English requests for character histories, 285 replies gave the required evidence and pictures, up from 276. On the paired Chinese requests the count rose from 243 to 253. The page supplied one signal that the question reader lacked. It showed **how many drawings were available** for the answer.

The [question reader](../) still generates a title and consults the library once. After that lookup, each of three writing models receives a weight proportional to its original routing probability times the observed frequency of the drawing count for that writing task. The [21 frequencies](fit.json) cover zero through six positions, with one observation added per bin. The highest weight selects the model that writes the answer. An absent entry leaves the first selection in place. This is a small learned choice within a larger system. Its cost excludes the shared language model, catalogue, question reader and writers.

| Task after consultation | English before → after | Chinese before → after |
|---|---:|---:|
| History, 320 entries | 245 → 248 | 263 → 263 |
| Reworded history, 320 | 276 → 285 | 243 → 253 |
| Plain history, 320 | 289 → 289 | 283 → 283 |
| Ordering, 256 | 245 → 246 | 136 → 136 |

On the reworded set the English reader gained nine successes and lost none. The Chinese reader gained eleven and lost one. The 95% paired entry intervals for the improvement were 1.25 to 4.69 and 1.25 to 5.31 percentage points respectively. On the separate dictionary test the count rose from 55 to 57 out of 64. The [comparison](result.json) passed all 20 [specified checks](design.md). These are familiar tests on edited prompts. Ordering in Chinese remains weak. A reply can also reproduce its supplied entry accurately even if the source's dating is disputed.

## An intervention in the reading room

Open the [guided reader](http://127.0.0.1:8180/?mode=reference&writer=guided) on the host running the model. Questions go through the same visual reader whether typed or supplied as marks. A model chooses the title, retrieves an entry and can quote text and select pictures. The catalogue supplies those original drawings. This is a source-assisted result.

In the [browser replay](browser.json), 14 of 15 previously evaluated requests reproduced the archived answer. The entry for 重 had gained a Spring and Autumn period image in the installed collection. [Changing only the available drawings](versions.json) reproduced the difference between the two answers. In nine separate interventions, new drawings with no assigned spelling survived in the reply. The [joint release](freeze.json) and [verification](verification.json) retain the original outcomes. The interventions test image transfer, with no new semantic credit.
