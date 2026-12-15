# Reading a typeface from a set of pictures

The same classifier recovered every lowercase letter in **42 of 309** alphabets when each picture was read separately and **229 of 309** when pictures of the same style were read together. The second procedure received the images in a set with no names. It knew that two distinct pictures should select two distinct columns. That additional information was often enough to resolve a local confusion.

[Design](protocol.md) · [Optimality and runner-up proof](proof.md) · [Frozen typefaces](panels.json) · [Letter results](letters.json) · [Page results](result.json) · [Implementation](../../../../../../../radial/ilm/matching.py)

## At the scale of a letter

The [previous map](../) learns regular-simplex directions from isolated letters. Each projection yields 26 scores for one picture. We retained the fitted map. A new assignment rule uses one representative of each distinct nonblank measurement, ignoring word order and frequency. It gives each representative its own column, choosing the largest attainable sum of scores. Exact original anchors keep their columns. The stored input and answer stream never undergo this replacement.

The test covered 103 held-out files from 25 filename families, each rendered at 19, 27 and 35 pixels. None was a training file. Some font designs can share outlines. At each size we sampled nested subsets in a fixed hash order. No measurements within these samples were blank or duplicates. Each assignment had a unique maximum. Rounding to units of 2⁻²⁰ changed no independent winner.

| Different letters available | Local hits | Joint hits | Corrected | Lost | Whole sets, local → joint, out of 309 |
|---:|---:|---:|---:|---:|---:|
| 4 | 1,072 / 1,236 | 1,077 | 7 | 2 | 188 → 193 |
| 8 | 2,142 / 2,472 | 2,168 | 36 | 10 | 132 → 145 |
| 16 | 4,286 / 4,944 | 4,409 | 170 | 47 | 76 → 109 |
| 26 | 6,956 / 8,034 | 7,599 | 723 | 80 | 42 → 229 |

Giving each family equal weight, accuracy with all 26 letters rose from 84.76% to 92.37%. The mean paired difference was 7.61 percentage points [5.53, 9.64]. The rate of complete alphabets rose from 13.67% to 71.78%, a difference of 58.11 points [46.33, 69.11]. Both primary checks passed. Intervals used 10,000 draws of whole families. The Z003 family lost 3.85 points in letter accuracy. With four letters the mean gain was only 0.39 points and the lower limit rounded to zero.

A simpler comparison with nearest pictures rose from 5,327 to 6,986 hits and from 4 to 141 complete alphabets. The repertoire constraint therefore helps even without the learned projection. The two faces used to diagnose the problem, Lato Italic and Ubuntu Mono, improved from 24 and 23 correct to 26 each on their complete reference sets. Those two results lie outside the new font sample.

The 309 full sets cost 33.94 ms for the independent classifier and 433.32 ms for joint decisions on one CPU, summed over all sets. That extra time covers deduplication, assignment, certificate checks and remapping the sensor rows. It excludes rendering and the separate solver replay. No fitted parameters were added.

## Does the change reach the answer?

For each of the 65 earlier pages of *Word Origins* we grouped just the pictured requests of one style for that page, including questions about entries absent from the page. The reader saw one question at a time through the resulting coordinates. Each item required both the printed heading and the date tag at the correct positions. The set of queries is additional information. A lone user question cannot claim these scores.

| Fixed reader | Development, out of 281 | Test, out of 292 |
|---|---:|---:|
| Ordinary | 280 → 280 | 291 → 291 |
| DejaVu Serif | 280 → 280 | 291 → 291 |
| Lato Italic | 149 → 276 | 163 → 288 |
| Ubuntu Mono | 144 → 254 | 167 → 279 |

The test collections contained 10 to 20 different marks per page. On Lato Italic, 125 incorrect pairs became correct and none went the other way. On Ubuntu Mono the gains and losses were 114 and two. The stricter check requiring all reference centres counted 259 and 251 pairs respectively. All absent questions were rejected, as before.

Giving each page equal weight and averaging its three changed faces, the mean gain was 27.62 percentage points [22.56, 32.94] on development and 27.09 [22.05, 32.33] on test. Intervals used 10,000 paired draws of pages. The second reader, Predict, gained 21.35 [16.58, 25.91] and 21.03 [16.81, 25.43] points. Its test counts rose from 184 to 280 on Lato and from 191 to 277 on Ubuntu Mono. With all the keys of a split pooled by style, each face supplied 26 unique measurements in development and 25 in test. That diagnostic recovered the ordinary sensor inputs across both splits. The original scores of [the independent reader](../) remain unchanged.

The [replay of the inputs](freeze.json) took 115.95 seconds. All 65 photographs yielded their original streams. Of 27,504 decisions 26,632 reused a previous batch with identical numerical inputs, page, and model, eight reused such a batch in this run, and 864 required a fresh forward pass. The 1,728 new address distributions reproduced both selected probabilities in their original precision. All returned or absent image addresses were checked. The first grading process failed at import before opening any grades. After correcting the import, a [separate recount](replay.json) verified 192,528 measurements, 91,680 transition indicators and 168 interval summaries. [Page counts](pages.jsonl.gz) and [complete letter decisions](faces.jsonl.gz) include the failures.

## What the constraint means

The input must be a single consistent typeface in the declared repertoire. Two renderings of the same letter at different sizes, a mixture of faces or a new symbol can violate that assumption. Requiring distinct choices then forces errors, even when the unconstrained answer is correct. A unique maximum only certifies the preferred assignment under the given scores. Keep independent projection for a single key and the raw image path for unknown alphabets. [Alphabet-image matching](https://doi.org/10.3384/ecp183154) has a history in document analysis. The comparison here measures what this constraint contributes to complete image answers from an unchanged page reader.
