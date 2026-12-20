# Reading half the visual positions

[Design](protocol.md) · [Method](method.md) · [Image choices](sources.json) · [Training](fit.json) · [Answers and intervals](result.json) · [Recount](recount.json)

**Keep the full image for general reading.** A small network learned to predict missing features from the surrounding image. Its mean squared error fell by 27.2% against interpolation. Keeping the least predictable positions still lost 218 exact chart answers and nine illustrated answers. Reducing the original resolution preserved more answers and cost less than selecting surprising marks after the visual encoder.

## What could be predicted?

We used 3,681 training pictures and 414 separate checks after excluding one overlap from the initial 4,096. They included charts, scientific illustrations, character formation, bilingual passages and pages from books. The prediction target was a direction in the fixed visual encoder. Neither a question, an answer nor a class label was used to teach the 823,328 prediction parameters.

The predictor saw 1,032,437 non-anchor positions in each of 12 passes. It improved on interpolation at 99,361 of 112,943 withheld positions, reducing mean squared distance from 0.43162 to 0.31421. These positions are withheld *after* encoding. The neighbouring vectors already reflect the whole picture. The experiment borrows the hidden representation target from [I-JEPA](https://arxiv.org/abs/2301.08243). [ApET](https://arxiv.org/abs/2602.19870) also applies approximation error to token selection. Here a learned predictor and interpolation share exactly the same anchors, spatial coordinates and budget.

## What could be read?

One Qwen3-VL-2B-Instruct backbone with the [frozen EquiSymbol update](../visual-dialogue/predict.json) received the same question through each route and wrote a visible reply. The output stream itself supplied feedback. No option list was used to restrict generation. The first score requires a complete normalized ChartQA answer. The second also accepts whole decimal numbers within 5% of the reference, with percentages converted to fractions. The last requires a single correctly chosen MMMU option letter. All require the model to stop.

| Treatment | Exact chart /2,500 | Relaxed chart /2,500 | Illustrated /487 | Median chart time | Median illustrated time |
|---|---:|---:|---:|---:|---:|
| All positions | 1,732 | 1,962 | 243 | 82.38 ms | 57.18 ms |
| Regular grid | 1,341 | 1,717 | 235 | 75.06 ms | 50.10 ms |
| Interpolation error | 1,541 | 1,801 | 230 | 75.41 ms | 49.84 ms |
| Learned error | 1,514 | 1,789 | 234 | 75.83 ms | 50.41 ms |
| Lower resolution | 1,632 | 1,868 | 238 | 62.72 ms | 41.88 ms |
| Learned error on displaced images | 93 | 253 | 192 | 76.56 ms | 50.34 ms |

On charts the learned rule gained 50 and lost 268 against all positions, a change of −8.72 percentage points (paired 95% interval −10.15 to −7.33). It beat the regular grid by 6.92 points (5.24 to 8.65) and trailed interpolation by 1.08 (−2.24 to 0.08). It kept 580 of 1,250 human questions and 934 of 1,250 machine questions correct. Full reading gave 692 and 1,040 respectively. Removing all 41 questions on charts that overlapped previous supervision or evaluation left 1,495 versus 1,707 of 2,459.

The illustrated set repeats the [mixed-image comparison](../mixed-reading/). All 487 full replies matched that archive. The learned rule gained 12 and lost 21, a change of −1.85 points (−4.12 to 0.41). Its differences against the regular grid and interpolation were −0.21 (−2.45 to 1.85) and +0.82 (−1.03 to 2.67). Lower resolution lost 4.00 points on charts (−5.18 to −2.81) and 1.03 on illustrated questions (−3.28 to 1.03). Even this faster setting missed the three-point lower limit. We resampled 1,509 chart identities or 486 question groups, with all their answers, in 10,000 paired draws.

## What was saved?

The learned rule cut visual positions from 1,099,009 to 550,570 and from 204,290 to 102,334. It still encoded all pixels and computed prediction errors. The median times include input preparation inside the model, selection and writing one answer at a time on one RTX 4090 D. Summed model time fell from 210.94 to 196.58 seconds on charts and from 41.11 to 37.50 seconds on the illustrated questions. Including glyph packet readback gave 232.25 to 217.99 and 48.54 to 44.57 seconds. Whole-board readings during the respective chart jobs were 58.72 and 52.36 kJ. The illustrated jobs used 11.56 and 10.42 kJ. They include startup and other board activity. These are single runs. Both quality checks failed, so the planned follow-up speed test for deployment was inapplicable.

[Feature extraction](features.json) took 163.7 s and the [predictor fit](fit.json) took 16.6 s including checks. Peak device allocation during the fit was 6,825,100,800 bytes. The 2B backbone and previous update remain necessary. No reduction in their parameter count follows from the smaller number of positions.

[All 17,922 answers](freeze.json) were saved before scoring. During readback the original fixed 48-action horizon needed to be supplied to a checker that expected a limit on every row. We used the original producer constant, then replayed every recorded glyph, boundary and stop. No emissions changed. The [independent calculation](../../../research/predictable_marks/recount.py) verified the publisher labels, costs, exact and relaxed counts, gain and loss tables and 90 paired intervals. Full pictures and answer streams remain private.
