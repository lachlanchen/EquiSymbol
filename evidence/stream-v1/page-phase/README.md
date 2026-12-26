# A reader can lose the answer in the space between characters

[Protocol](protocol.md) · [Spacing and reading order](theory.md) · [Lean checks](proof.json) · [Rendered views](data.json) · [Output closure](sealed.json) · [Scores](result.json) · [Recount](recount.json)

Changing the gaps between lines and between columns let the same frozen reader answer **13 of 32** previously missed questions. Each change was a reversible map on RGB pixels. It left every nonwhite pixel intact. The model received one picture at a time with the same instruction. No transcription, answer candidates or second try entered the reader.

| View | Square exact | Both | Ends | Column starts | Proportional exact | Both | Ends | Gains / losses in proportional type |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 27 | 6 | 12 | 2 | 31 | — |
| Origin | 0 | 0 | 29 | 3 | 14 | 3 | 32 | 2 / 0 |
| Patch | 0 | 0 | 26 | 5 | 12 | 3 | 31 | 3 / 3 |
| Merge | 0 | 0 | 28 | 4 | 13 | 3 | 31 | 3 / 2 |
| Tight | 15 | 3 | 31 | 0 | 14 | 3 | 32 | 2 / 0 |
| Lines | 13 | 4 | 31 | 0 | 14 | 3 | 31 | 3 / 1 |
| Flow | 13 | 3 | 31 | 0 | 14 | 3 | 31 | 3 / 1 |

Exact and Ends count stopped exact replies and natural endings out of 32. Both requires two exact replies on one passage out of 16. All 448 intact replies were legible. Removing either the question or the passage gave zero exact answers in every row. Each column start matched the first eight non-whitespace characters down the far right column, including punctuation. A shorter test of the first four gave the same counts. No answer matched the first four in row order. Column starts identify some cases of vertical copying. Most errors have no such signature.

Origin adds a white border on the right and bottom. Patch and Merge move the image diagonally by eight or sixteen pixels on that larger canvas. All three gave zero exact answers on square type. Tight closes short runs of white columns. Lines widens internal line spaces. Flow does both. Each of the latter three retained the two square successes of the earlier historical reader. Flow retained all eight earlier proportional successes as well.

**The specified comparison was Flow.** Its square-page gain was 40.6 percentage points [21.9, 59.4] using 10,000 paired draws of whole passages. It gained 6.25 points [−6.25, 18.75] on the proportional setting. The result qualifies for a new test. Tight's larger raw score is exploratory. These are the [same pilot pages](../printed-language/). Seven of the sixteen passages have whole-field matches in adaptation. The comparison establishes a change of behaviour with input geometry on this sample. These scores alone cannot identify the internal cause or establish transfer.

## Cost and limits

Flow used 25,732 versus 22,656 image positions over the 32 square pages. Tight used 20,720. On proportional pages the counts were 22,176 for Flow and 16,320 for Original. The [1,152 new responses](write.json) took 556.3 seconds on one RTX 4090 D, 16.74 GiB peak allocation and 144.7 kJ for the whole board. The [second calculation](recount.json) verified all 1,344 responses including the original 192 and all 14 paired intervals. Per-view character and decision totals are in the [score table](result.json). The [new training comparison](../twin-print/protocol.md) reserves distinct articles before fitting the two layouts. The archived pilot and defaults remain intact.
