# Predicting language positions from printed cells

[Design](design.md) · [How the labels were assigned](method.md) · [Free response test](transfer/)

A printed letter can begin several byte tokens. A word can also occupy several glyph cells and just one language position. For each cell the reader estimates how many token starts belong to it and up to four ordered addresses. Concatenating the local lists recovers the original order when the starts and addresses are correct. The limit of four uses one Unicode scalar per printed cell in this training material. The image stream keeps every picture, including those assigned zero starts.

We changed the final scoring rule in three equal-schedule fits. The table reports the number of learned readout values, all learned and fixed entries beyond the same 79,524,480-parameter assistant, covered positions with the whole local address list correct, and strips with an exact sequence of token IDs. All three include the same 908,352-value camera.

| Scoring rule | Readout | Additional values | Correct lists / 1,737,993 | Exact strips / 15,554 | Token edits / 631,825 |
|---|---:|---:|---:|---:|---:|
| [One row per token](ordinary.json) | 4,206,576 | 8,917,493 | 1,713,517 | 6,670 | 25,972 |
| [Four shared directions](projected.json) | 134,668 | 4,845,585 | 1,702,877 | 4,640 | 35,649 |
| [Reuse language embeddings](tied.json) | 163,840 | 4,874,757 | 1,718,677 | 7,532 | 20,491 |

Reusing the assistant's existing embeddings improved the exact strip fraction by **5.55 percentage points** over one row per token, giving equal weight to source families (paired 95% interval +4.42 to +6.68). This method has to load those embeddings. The competing character reader needs 6,738,948 additional values, including its visual prototypes. Counting the shared language model as well, the reduction is 2.16%. The four-direction model had the smallest readout and made the most edits.

The [scores](score.json) exclude 291 positions without a training index from the primary denominator. A further 601 have an index and a missing evaluation picture. All 892 receive zero image features. Counting every absent image as an error gives 1,718,663 of 1,738,284 positions for the selected model. The [recount](verification.json) resamples 2,580 families. Correct lengths on just 9,452 strips led to the [language test](transfer/) and the [fixed-width alternative](../scalar/).
