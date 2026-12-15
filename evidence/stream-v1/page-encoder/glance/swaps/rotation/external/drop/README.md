# Selecting an unknown drawing in an English passage

The earlier reader solved 23 of 64 reused English pages. On a [separately specified](protocol.md) set of 127 new articles the same reader solved **3 of 127**. Complete recovery required returning the right original picture at the right address in all eight trials, two questions for each of four rotations. Differences between these collections include topic and question style. They cannot identify an effect of changing language.

We used [DROP](https://aclanthology.org/N19-1246/) training passages as held-out evaluation material for these four frozen readers. Prior ILM work used DROP validation. The [screen](inputs.json) excluded validation families, normalized text overlaps and questions used in earlier comparisons. Of 5,565 candidate paragraphs, 536 families qualified. We had distinct drawings for a further 127 articles after the preceding comparison. The enrolled sample contains 82 American football articles and 45 history articles. Each contributed two separate extractive answers. Numerical, date and multi-span annotations were excluded. This does not measure arithmetic or leaderboard performance.

| Frozen reader | Correct of 1,016 | Both correct of 508 rotations | All eight of 127 articles | Erased question, of 1,016 | Original text, of 254 |
|---|---:|---:|---:|---:|---:|
| Original | 4 | 0 | 0 | 0 | 14 |
| Repeated text | 3 | 0 | 0 | 7 | 12 |
| Mean exchange loss | 288 | 44 | 2 | 258 | 12 |
| Largest exchange loss | 369 | 63 | 3 | 284 | 9 |

The largest loss gained 7.97 percentage points on individual choices against the mean loss (paired article interval +5.71 to +10.33). The complete-article interval against mean loss was 0 to +2.36 points. Against both repeated text and question erasure it was 0 to +5.51. None cleared the required positive lower endpoint. On original text the interval against repeated text was −3.54 to +1.18, below the prespecified −3 point floor at the lower end.

The erased reader still found 284 answers with questions reduced to blank cells of the same widths. Visible context, image distinctiveness and length alone can account for many individual hits. With the real question, 786 choices had the right width but only 377 began at the correct site. Giving the correct length in advance raised individual hits to 464 and complete pages to 6. The more important error here is which mark the question selects. We keep the ordinary reader as the default.

The [joint output record](freeze.json) covers 2,286 requests and 9,144 outputs in 21.42 seconds on one RTX 4090 D, with 119,276,544 bytes of peak allocated device memory. The [independent audit](verified.json) checked 566,199,168 interval scores and the original returned pixels before [grading](result.json). The [prior study](../) describes the shared implementation. This [source adapter](../../../../../../../../research/reserve_drop_drawing.py) preserves all individual passages and assignments privately.
