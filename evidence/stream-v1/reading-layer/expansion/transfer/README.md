# Reading a passage through the language layer

[Visual training](../) · [Language protocol](design.md) · [Predictions](freeze.json) · [Scores](result.json) · [Recount](verification.json)

The [selected reader](../score.json) predicts an ordered list of language positions for each character image. The 79.52M assistant received either the embedding of each most probable address or the posterior mean of all legal embeddings at that position. Neither route supplied a text transcription. Both used the most probable count. The comparison reader first recognized characters and then applied the assistant's tokenizer.

The input was separated print, with a typed question for passage reading. For each language we counted exact stopped replies and articles with both questions right. The translation columns give mean chrF2 for 128 requests in each target language. The material had been measured in earlier comparisons.

| Input | EN / 192 | Both / 96 | ZH / 152 | Both / 76 | To English | To Chinese |
|---|---:|---:|---:|---:|---:|---:|
| Character reading | 92 | 20 | 31 | 4 | .5479 | .2529 |
| Most probable address | 73 | 15 | 29 | 3 | .5435 | .2485 |
| Posterior mean | 71 | 13 | 28 | 3 | .5391 | .2533 |
| Other passage or source, most probable | 3 | 0 | 0 | 0 | .1817 | .0177 |
| Other passage or source, posterior mean | 1 | 0 | 0 | 0 | .1820 | .0178 |

Both direct routes missed the limit of three lost English articles. The change from the character reader was −5.21 percentage points for the most probable address (paired 95% interval −11.46 to +1.04) and −7.29 for the posterior mean (−13.54 to −1.04). Identical results on both questions were rare enough in Chinese that losing one article already changed the score by 1.32 points.

### Where did the sequence change?

[Replacing the lists](breaks.md) only at positions with the wrong count left 312 of 1,173 token edits in English passages. Replacing only lists with the correct count left 871. In Chinese these interventions left 124 and 201 of 325 edits. They supply token identities wherever they intervene. A single change may also change the alignment of later terms. The next [scalar model](../../scalar/) assigns exactly one optional reading to each physical cell before tokenization.
