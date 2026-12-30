# Two coordinates for one printed character

The smaller optical network read **326 of 512 English answers and 170 of 512 Chinese answers** exactly through the same frozen reader. The full table gave 330 and 168. Two independently normalized coordinates reduced the camera by 43.33%. In both languages the lower limit for the change in exact accuracy stayed above the registered margin of −3 percentage points. The smaller network had a serious weakness on a new style of Chinese print.

[Registration](protocol.md) · [Training](learning.md) · [Likelihood and proof](likelihood.md) · [Measurement](measurement.md) · [Questions](../two-questions/source.json) · [Restoration](restore.json) · [Checks](seal.json) · [Results](result.json) · [Recount](check.json)

## What the coordinates replace

A shared camera reads whole lines. At each frame it can choose a blank, a printable ASCII shape or an event covering 8,191 more shapes and one open address for unknown ink. **Table** scores these 8,192 choices directly. **Pair** predicts two positions on an image-derived grid of 128 rows and 64 columns. A row and a column name the shape together. The conditional probability is their product. If two shapes differ in both row and column, putting mass on both also assigns mass to the crossed cells. This restriction buys fewer parameters.

We trained on 98,304 English strips, 65,536 segments of Chinese training passages and 32,768 lines of shuffled shapes. Both cameras received the same 24,576 updates over 12 passes and used the same 1,983,104 shared parameter positions. Each started from the earlier English camera. Both use the same orthonormal contrasts at the first decision. Pair also uses contrasts for the row and the column. In [FrameAlphabet](../../../research/formal/FrameAlphabet.lean), a reversible relabeling on the transcript and blank lets us evaluate an exact alignment sum without forming every probability in the large alphabet. The [preflight](preflight.json) compares numerical derivatives. The final Pair argmax agreed with explicit joint expansion on all 165,888 checked frames.

| Cost | Pair | Table |
|---|---:|---:|
| Extension weights | 36,670 | 1,581,056 |
| Entire camera | 2,019,774 | 3,564,160 |
| Camera file and grid, bytes | 8,906,982 | 15,084,622 |
| Training loop, s | 366.9 | 459.8 |
| Whole fit process, s | 401.0 | 486.5 |
| Measured board energy during fit, kJ | 109.83 | 138.16 |
| Warm pass over 64 pictures, s | 0.949 | 0.871 |

The grid accounts for 811,046 bytes in each column. These are camera counts. Root, the shared question reader, adds its own weights. The [Pair](pair.json) and [Table](table.json) fits each ran once on the same RTX 4090 D with one CPU. Board energy excludes the host. The camera time is a median over five passes after warm-up. Pair took longer on these pictured pages.

## Each page has two questions

The [English](https://proceedings.mlr.press/v119/miller20a.html) and [Chinese](https://github.com/UKPLab/m2qa) collections each supplied 64 news and 64 review articles, each printed in two faces. The two questions arrived as typed text in order. Exact agreement removes whitespace. Every row uses 256 replies. These documents have been used in earlier assessments. We found no matching whole passage or shared 47-character run in the normalized texts from the screened Joint and conversation training material.

| Collection | Pair | Table | Earlier regions |
|---|---:|---:|---:|
| English news | 173 | 175 | 178 |
| English reviews | 153 | 155 | 155 |
| Chinese news | 101 | 102 | 103 |
| Chinese reviews | 69 | 66 | 70 |

Pair minus Table was −0.78 points in English (95% interval −1.76 to 0.00) and +0.39 in Chinese (−1.95 to 2.54). All 10,000 paired resamples kept both questions and prints together. With another page, Pair gave 0 and 2 exact answers. With typed pages, each used once, Root gave 166 of 256 and 87 of 256. Of 256 sessions per language, Pair answered both questions exactly in 108 and 30. The earlier camera gave 111 and 31. The pooled lower bound against that camera was −2.34 points, below the −2.00 criterion. Neither Chinese exact accuracy nor Chinese transcription showed a reliable gain. [The existing reader remains in use](delivery.json).

## Where type changes the conclusion

In the separate [restoration diagnostic](restore.json), 192 new Chinese passage strips used familiar training faces. Pair read 191 strips exactly and Table read 192. Another 192 used the withheld AR PL UKai face. Pair had zero exact lines and 2,233 edits in 4,608 target positions. Table had two exact lines and 1,427 edits. These were independently sampled text strips, so the difference does not isolate the effect of a font on identical text. Neither camera has shown reliable transfer to this style.

All 6,656 answers were delivered. This count includes controls, partial spellings and wrong answers. The [reference join](../two-questions/join.md) initially refused a file containing 32 extra candidates. We kept the full predictions and matched all 256 previously selected articles by identity and content. An independent recount checked 882 contrasts and recovered the same decision.
