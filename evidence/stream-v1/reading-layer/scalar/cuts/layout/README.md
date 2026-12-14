# Reading a line break without adding a character

[Design](design.md) · [Saved predictions](freeze.json) · [Pixel and boundary check](confirmation.json) · [Article scores](result.json)

The [automatic camera](../../../../flow/) can put a synthetic marker between rows. If the reader treats this marker as a printed cell, a single gap can change a word and the number of language positions. Here we kept the [original scalar predictions](../) on every physical cut and let a 7,811-parameter model see the estimated letters and geometry. It can choose a space, a newline or no separator. No physical rectangle can be removed. Of the 2,886 layout decisions, 1,645 selected a space, 1,207 joined the rows and 34 kept a newline.

| Print | Raw edits | Learned spacing | Exact replies before → after | Both correct before → after | Larger reader, both |
|---|---:|---:|---:|---:|---:|
| Clean English | 862 | 122 | 69 → 87 / 192 | 12 → 18 / 96 | 17 |
| Damaged English | 864 | 122 | 67 → 87 / 192 | 12 → 18 / 96 | 20 |
| Clean Chinese | 936 | 271 | 27 → 32 / 152 | 3 → 3 / 76 | 5 |
| Damaged Chinese | 903 | 232 | 27 → 32 / 152 | 3 → 3 / 76 | 5 |

The 95% paired intervals for the mean reduction in character error on damaged pages were 1.41 to 1.45 percentage points in English and 2.59 to 2.75 points in Chinese. The intervals for changes in the fraction of articles with two exact answers included zero in every comparison with the raw estimates. Even a sharp drop in transcription errors can leave both questions unanswered.

Always inserting a space gave 115 and 117 edits on the two English sets, slightly better than the learned choice. It made 835 and 802 edits in Chinese. Always joining lines produced 345 and 308 Chinese edits, and 862 and 864 in English. The earlier camera's decisions applied to the scalar readings changed nine page strings relative to the new decisions. Tokenizing the entire request instead of its fields yielded identical prompts and answers for that control.

The [compact rule](design.md) passed all eight practical checks on reused development inputs. A new material test is required for generalization. We reconstructed every prompt, answer picture, original position and natural stop for 3,440 requests (1,390 distinct model calls). The metadata writer initially referred to a missing source constant after saving grades. The second run required all 3,440 grades to match the existing file before creating the report. No predictions were replaced.
