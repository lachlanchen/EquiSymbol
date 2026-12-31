# Two independent questions on one page

In how many passages can a reader find both answers, in either of two typefaces? The [Motion reader](../turn-memory/) returned all four exact spellings on **55 of 128 English passages**. The earlier 2B visual assistant did so on 21. In every one of the 55 complete cases Motion also pointed to the right places on the page. It missed at least one answer in 73. Treat its answer as a suggestion and check the source.

| Pages | Motion | With earlier question | Pictured question | Typed page¹ | Earlier installed | Interaction | Qwen 2B | Displaced page |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| English news |30|34|30|32|1|8|16|0|
| English reviews |25|22|25|26|0|1|5|0|
| Chinese news |11|8|11|13|0|1|1|0|
| Chinese reviews |3|5|3|4|1|0|0|0|

Each row contains 64 passages. Every response had to stop, reproduce an accepted answer with its original case and punctuation, and tolerate only spacing changes. ¹When the page came as type, token addresses or a saved glyph stream, the score required both questions in that single presentation. All three channels agreed on every one of 512 questions. All remaining columns require both printings. The earlier readers and Qwen use the [recorded comparison](../reading-confirmation/) on these same inputs. No bilingual reader qualified for this run.

## What changed

Motion was trained to follow English conversations. On independent English lookups the advantage over Qwen was 26.56 percentage points (paired 95% interval 17.19 to 35.94), over Interaction 35.94 (27.34 to 44.53) and over the earlier installed reader 42.19 (33.59 to 50.78). It recovered all four locations on 56 pages. The Chinese stress test gave 14 complete spellings and 16 complete locations on 128 pages. Its advantage over Qwen was 10.16 points (5.47 to 15.63). Three complete readings among 64 Chinese reviews limit the case for using this reader in Chinese.

For individual questions the two printings gave 251 and 253 exact answers out of 512, compared with 118 and 135 for Interaction and 134 and 126 for Qwen. Including the other question as history gave 48 gains and 59 losses on these 1,024 requests. At the passage level it helped on 14 and hurt on 14 (difference 0 points, interval −3.91 to 3.91). There is no demonstrated advantage to either history policy on independent questions. The top displayed score also needs care. In 113 calls at or above .95 the average score was .978 and 92 answers were right (75/84 English and 17/29 Chinese).

## Scope and cost

This is a repeat comparison on [SQuADShifts](https://proceedings.mlr.press/v119/miller20a.html) and [M2QA](https://github.com/UKPLab/m2qa). Earlier results shaped the design. A [screen](source.json) against the 6,540 and 28,941 additional supervised stories found no matching passage or run of 47 normalized letters or digits. It cannot establish independence from all pretraining. Intervals use 10,000 matched draws within collections under the [protocol](protocol.md). They exclude uncertainty from retraining.

One RTX 4090 D and one CPU core served [5,632 fresh calls](english.json). Restore took 5.69 s. On separate typed questions about printed pages the first call took 3.68 s, the median 107 ms and the 95th percentile 193 ms. These times include answer glyphs and exclude the interface. The full run took 555 s. The [recount](check.json) checked all new calls and 126 intervals against the [closed outputs](seal.json) and [measurements](result.json). Individual documents and replies stay local.
