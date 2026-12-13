# Does the drawing match the source?

A reader returned the wrong historical form of 山 after a single illustration was replaced on its page. Both the caption and the writer's choice of position survived the edit. The new [edition check](../../../../radial/stream_source_evidence.py) compares every pictured cell with the corresponding rectangle in the mounted article, including dimensions and all four colour channels. It shows which input cells supplied each returned picture, even when the source has no verified edition. The check cannot change a model decision.

## Results on 256 articles

| Input | Edition status | Original matches in their expected positions |
| --- | --- | ---: |
| Unchanged | 256 identical | 779 of 779 |
| Reversed sequence of captioned pictures | 256 identical | 779 of 779 |
| Rotated images under unchanged captions | 256 changed | 0 of 779 |
| One channel changed in one picture | 256 changed | 523 of 779 |
| Damaged printed caption | 256 unverified | No positions certified |

All [registered checks](plan.md) passed in the [pixel replay](result.json). The comparison assigned all 779 rotated drawings to their original stages. None of the 256 single-pixel edits matched any original at its new value. The test took 31.14 seconds including assembly and independent checks, with one CPU core and no swap.

Four preserved browser exchanges matched the edition. In the fifth, the model had returned two images. Only the second survived the check. The first came from the altered rectangle at position 1,150 (counting from one) in the supplied stream. The [earlier browser recording](../browser.json) uses the desk from commit `abd83d5`. All ten files in the recording match that revision.

A match establishes fidelity to the local edition. A reader can still choose the wrong character, mistake a period or give an incorrect explanation. An unverified drawing remains available for export, editing and reuse in a new question.
