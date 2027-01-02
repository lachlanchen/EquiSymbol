# Quoting every shape the reader knows

**The same reading model answered 182 of 246 Traditional Chinese questions after acquiring the missing writing shapes, up from 109.** In 61 of the 76 gains, an accepted string became writable in the recorded transcription. Three previously correct answers were lost. The smaller forced-span reader answered 134.

[Plan](protocol.md) · [Geometry](geometry.md) · [Responses](responses.json) · [Pixel check](verification.json) · [Accuracy](score.json) · [Directory transfer](directory_score.json)

## A larger set of quotations

The original camera could propose more shapes than the writer could return. We gave every recognized form a singleton output address. We kept all prior addresses and task weights. The inventory grew from 8,286 to 10,120 forms and acquired 2,106 additional actions. Existing pretrained rows supply the outputs, including 1,520 built from the mean of existing pieces. There are 5,391,360 additional stored values in this projection. The [original 4B system](../answer-runs/) and its 1,474,560 fitted reading parameters remain necessary. No optimization took place here.

Across 1,910 photographed passages and questions, 367 had one or more unavailable marks. The expansion changed 346 inputs and left 30 with at least one blocked mark. The number of blocked occurrences fell from 12,578 to 55. The 246 Traditional Chinese inputs had no remaining blocked mark, and the count of printable answer locations across them rose from 1,166,370 to 12,797,282. This count includes repeated occurrences and many irrelevant phrases.

All 10,120 forms passed a round trip through the camera, storage and writer feedback. Among 303 nonempty outputs on affected inputs, 98 included at least one additional shape. The 150 added marks in these outputs comprised 94 distinct shapes.

## The earlier 1,910 questions

Positive counts answerable requests in ordinary use. The exchanged museum pictures keep the original answer keys for a negative control. Literal counts cases with at least one accepted string present exactly in the writing plane of the observed page. Small is the original forced-span browser result. The arrows show counts before and after expanding the writer. Gain and loss count changed decisions. Refusal counts correct stops on the unsupported half of each mixed panel. Both counts pairs with two correct decisions, including the negative in paired support tests. On the external panel the two signs are separate groups.

| Inputs | Positive | Literal | Small | Exact | Gain / loss | Refusal | Both |
|---|---:|---:|---:|---:|---:|---:|---:|
| Traditional Chinese | 246 | 153 → 228 | 134 | 109 → 182 | 76 / 3 | — | 27 → 69 |
| English | 256 | 253 → 253 | 204 | 216 → 216 | 0 / 0 | — | 94 → 94 |
| Simplified Chinese | 256 | 249 → 249 | 162 | 173 → 173 | 0 / 0 | — | 61 → 61 |
| English at an angle | 96 | 95 → 95 | 78 | 80 → 80 | 0 / 0 | — | 35 → 35 |
| Chinese at an angle | 96 | 89 → 89 | 62 | 65 → 65 | 0 / 0 | — | 22 → 22 |
| English, mixed | 128 | 128 → 128 | 97 | 102 → 102 | 0 / 0 | 108 → 108 | 84 → 84 |
| Chinese, mixed | 128 | 125 → 125 | 48 | 66 → 66 | 0 / 0 | 104 → 104 | 56 → 56 |
| DuReader Checklist | 128 | 117 → 117 | 19 | 28 → 28 | 0 / 0 | 118 → 118 | — |
| Chinese question on English | 96 | 96 → 96 | — | 61 → 61 | 0 / 0 | — | 20 → 20 |
| Museum | 48 | 42 → 44 | 38 | 39 → 43 | 4 / 0 | — | 16 → 19 |
| Exchanged museum | 48 | 0 → 0 | 0 | 0 → 0 | 0 / 0 | — | 0 → 0 |

The Traditional Chinese gain was 29.67 percentage points over the previous writer, with a paired 95% interval of 23.17 to 36.18. The gain over the smaller reader was 19.51 points with limits of 12.60 to 26.42. The analysis resampled the 123 source groups 10,000 times. Both questions were right on 69 pages, up from 27. Positive refusals fell from 28 to 10, and mean normalized F1 rose from 0.680 to 0.895. Of 75 newly available literal answers, the writer recovered 61. Another 15 gains and three losses occurred where an accepted answer was already available.

The English and Simplified Chinese exact counts held steady. On the museum material the change was four additional answers on 48 questions. On exchanged museum pictures the writer still returned one unsupported reply in 48. Checklist remains weak at 28 of 128 answerable questions although 117 input pages contain a literal answer in the writing plane.

## Transfer to published service listings

All [directory views](../column-reading/) use the same 36 pictured listings with the same learned weights and input readings. Each row uses four fields per language per district and one question per listing with no answer. The final columns give changes in exact answers as percentage points and paired 95% percentile intervals from 10,000 resamples of districts.

| View | English / 72 | Chinese / 72 | Both / 144 | Located / 144 | Refused / 36 | Change | Interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original by rows | 37 → 37 | 32 → 53 | 69 → 90 | 69 → 90 | 36 → 36 | 14.58 | 10.42 to 18.75 |
| Original by columns | 64 → 64 | 32 → 53 | 96 → 117 | 96 → 117 | 36 → 36 | 14.58 | 10.42 to 18.75 |
| Exchanged by rows | 45 → 45 | 42 → 56 | 87 → 101 | 87 → 101 | 36 → 36 | 9.72 | 5.56 to 14.58 |
| Exchanged by columns | 71 → 71 | 47 → 63 | 118 → 134 | 118 → 134 | 36 → 36 | 11.11 | 6.94 to 15.28 |
| Typed | 71 → 71 | 54 → 72 | 125 → 143 | — | 36 → 36 | 12.50 | 10.42 to 14.58 |

In the original two-column view, Traditional Chinese answers rose from 32 to 53 of 72. The new counts were seven complete addresses, 15 telephone numbers, 15 fax numbers and 16 email addresses, each out of 18. English stayed at 64 of 72. All 21 gains also passed the field-location check. On typed input all 72 Traditional Chinese fields were correct. Rearranging the same page can still change a decision. The image result remains below the typed one.

## Whole-system costs and limits

Building the extended view took 6.75 s. The GPU stage took 266.0 s, including 146.8 s for the 1250 computed outputs and their storage. Peak allocated memory was 10.28 GiB and the measured board interval used 0.0098 kWh on one RTX 4090 D. Verification took 184.2 s and the original-panel scoring took 88.7 s. The separate [directory run](directory.json) took 209.5 s for 530 changed requests. The other 370 reused their original decisions. We checked all 900 directory records. Only aggregate results and hashes are released.

The register passed both prespecified comparisons and the retention tests. The updated application uses it only when a new writing shape occurs in the passage or question. All 1,564 unaffected input records kept the original decisions. In the same batches, 903 of 904 additional control computations with the expanded projection gave the same answer, source packet, interval and stop. The other computation changed its text and location while preserving the stop. This is why the full expanded calculation and the conditional policy must be distinguished.

The same questions appeared in earlier evaluations. The 18 directory districts are one publisher. Upstream exposure during pretraining is unknown. The procedure cannot identify a shape the camera has never learned, correct a misreading or guarantee that a quotation answers the question. Original marks remain available for inspection.
