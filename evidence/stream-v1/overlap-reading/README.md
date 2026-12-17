# How much of an answer lies beyond one field of view?

[Design](protocol.md) · [Mathematics](projection.md) · [Source selection](sources.json) · [Exposure screen](exposure.json) · [Questions](inputs.json) · [Predictions](freeze.json) · [Reconstruction](replay.json) · [Results](result.json)

A 960-mark reader can recover a passage that starts beyond its first view. On the same 256 questions in three formats, combining overlapping views found 14 more correct locations than reading only the first view in each format. The comparison with the strongest alternative for combining views remained inconclusive. The [Book desk](../desk-kit/) keeps the short reader as its default.

## Two questions per document

The 128 English paragraphs from SQuADShifts contain 961 to 3,153 marks each. Both questions on every paragraph exceeded the field limit when combined with the paragraph. The sample includes 64 Reddit comments and 64 paragraphs of news. All 422 long review paragraphs had previously encountered titles. One news paragraph in the 96 preliminary selections matched a training run of characters. We excluded it before selection. The multilingual initialization can have additional exposure.

The same 20,519,132-parameter model inspected each view. First reads just the opening window in the common partition. Local averages probabilities across views and Raw averages unnormalized weights. Overlap uses the interval probabilities in the 192 shared positions to estimate the relative weight of each view. Erased uses Overlap with the question content removed. On a print, a correct location requires exactly the visible source positions of one accepted answer. Spelling ignores whitespace. Both counts documents with two correct locations. Late counts individual hits among the 24 questions whose answers all begin beyond the first window.

| Input | First /256 | Local /256 | Raw /256 | Overlap /256 | Erased /256 | Late /24 | Both /128 | Spelling /256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct glyphs | 160 | 163 | 171 | 174 | 16 | 17 | 60 | 174 |
| Sans | 145 | 138 | 151 | 159 | 16 | 14 | 48 | 131 |
| Serif | 151 | 158 | 161 | 165 | 17 | 16 | 54 | 164 |

The last three columns use Overlap. Printing the same paragraphs in sans left a gap of 28 between correct placement and correct spelling. In serif the difference was one. Locating the ink and naming it are distinct decisions.

## Which comparison survived?

Intervals below are paired 95% percentile intervals in percentage points for the difference in correct locations. Each of the 10,000 draws resamples whole documents within each collection. Both collections have equal weight.

| Input | Overlap − First | Overlap − Raw | Overlap − Local | Overlap − Erased |
|---|---:|---:|---:|---:|
| Direct glyphs | [1.95, 9.38] | [−1.17, 3.91] | [0.78, 7.81] | [55.08, 67.97] |
| Sans | [2.73, 8.59] | [0.78, 5.86] | [4.69, 11.72] | [49.22, 62.11] |
| Serif | [2.34, 8.98] | [0.00, 3.52] | [0.00, 5.47] | [51.56, 63.67] |

Overlap beat the first window and the erased control in every format. It gained 7 and lost 4 direct glyph answers against Raw, gained 10 and lost 2 in sans, and gained 5 and lost 1 in serif. Its interval against Raw includes zero on direct glyphs and touches zero in serif. Raw itself had lower limits of 0, −1.56 and 0 points against First. Neither method met the [conditions for automatic use](protocol.md#decision).

On Reddit, Overlap located 75, 72 and 69 answers out of 128, respectively. On news the corresponding counts were 99, 87 and 96. Of the 24 late questions, 17 came from news. Longer text alone does not imply that most answers come late. The first window is a strong control on this sample.

## Reproduction

An independent computation recovered all 6,144 choices from the 1,536 recorded fields, including all four rules and both question conditions. It matched the saved answer and evidence frames. All 384 page observations completed. The maximum probability discrepancy was below 1.6 × 10⁻¹⁵. The GPU process took 62.70 seconds including restoration, the comparisons and archiving, on one RTX 4090 D and one CPU core. The board counter advanced by 4.84 kJ. The CPU reconstruction took 29.15 seconds and grading 15.14 seconds. These totals cover a multi-condition study. They do not measure the latency of a single answer. Original documents, questions, labels and replies remain private.
