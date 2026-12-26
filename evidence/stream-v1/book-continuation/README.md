# Which readers could continue the same book in two typefaces?

[Selection and grading](protocol.md) · [16 books and source addresses](panel.json) · [Frozen outputs](sealed.json) · [Masked reading](review.json) · [Results and paired estimates](result.json) · [Independent recount](recount.json)

Ink and Plane each gave an acceptable paragraph for nine of the sixteen works in **both** typefaces. Original did so on seven. The work-level 95% intervals for the difference from Original include zero. At this sample size the two gains and the rank order are uncertain.

| Reader | Serif | Kai | Both | Change from Original on both, pp | Eight-character starts, serif / Kai |
|---|---:|---:|---:|---:|---:|
| Original | 10 | 8 | 7 | — | 1 / 1 |
| Ink | 12 | 11 | 9 | +12.5 [−18.75, +43.75] | 1 / 1 |
| Plane | 13 | 11 | 9 | +12.5 [−12.5, +37.5] | 1 / 1 |
| Detail | 11 | 5 | 4 | −18.75 [−43.75, +6.25] | 1 / 1 |

The first three columns count complete coherent replies out of 16. Detail repeated material on ten Kai pages and one serif page. Its change from serif to Kai was −37.5 points [−68.75, −6.25]. Intervals use 10,000 paired book resamples and are descriptive. None of the 128 continuations literally reproduced the full successor. All were legible. One Original serif and two Detail Kai replies reached the decision limit. The other replies stopped naturally. No coherent grade failed a length or termination condition. Blank inputs gave four readable, naturally stopped replies (584, 114, 98 and 152 characters in table order). Blanks earned no credit.

## How to interpret the reading

A single model reviewer familiar with the project and the book titles saw one prefix and one anonymous continuation in each of 148 distinct displays. The reviewer marked 16 out of 16 genuine successors and one out of 16 paragraphs from another book coherent. Both calibration tests passed. Repetition, commentary and fragments failed. The reviewer could have memorised the originals, as could the inherited reader. This is a judgement about plausible local continuation. It cannot establish authorship, historical accuracy or novelty. One small preview initially looked empty. Reading the full display before sealing the votes resolved it as unrelated. The same grade applies to exactly duplicated displays for one prefix.

The [mask](mask.json) and [recount](recount.json) establish the denominator of **160** review items, comprising 128 continuations and 32 controls. The field `logical` in the original result receipt is an accounting error. Its formula gives 192. The grader's actual comparison asserts exactly ten entries per work. Four shared blank calls bring the generation count to 132, and are separate from the review. No score uses the incorrect field.

Original, Ink and Plane met the descriptive target of a third of works in both typefaces. No reader also qualified on the [earlier questions and continuation pilot](../printed-language/). Results on these sixteen works alone therefore cannot establish replication. Source editions are credited in the panel, from [Chinese Wikisource](https://zh.wikisource.org/).

## Execution

The four serial passes used 150.0, 108.9, 102.5 and 139.0 seconds. Corresponding whole-board readings were 34.8, 23.7, 22.7 and 32.1 kJ, with under 17 GiB allocated on one 4090 D. No training was performed on these books. [Commands and scoring](../../../research/book_continuation/) retain every stop, exact exposure check and private answer address.
