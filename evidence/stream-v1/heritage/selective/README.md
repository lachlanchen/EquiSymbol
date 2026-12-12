# Leave the drawing visible when the character is doubtful

A classroom or a reader of historical scripts may prefer an unlabelled drawing to a confident error. The [isolated sign reader](../README.md) accepted 131 wrong labels on the 272 drawings whose correct character was absent from training. A single change to the confidence threshold reduces this to **six**. The drawing remains an addressable image in either case.

| Decision on the original 13,701 held shapes | Labelled | Correct | Wrong | Correct among labelled | Labelled despite unseen character |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original operating point | 12,870 | 10,150 | 2,720 | 78.87% | 131 / 272 |
| Higher probability cutoff | 9,035 | 8,582 | 453 | 94.99% | 6 / 272 |
| Learned confidence | 9,193 | 8,726 | 467 | 94.92% | 9 / 272 |
| Probability sorted to the same count as learned | 9,193 | 8,706 | 487 | 94.70% | 7 / 272 |

Only the two middle settings use thresholds chosen on separate [calibration data](fit.json). The last row is a ranking comparison. The higher cutoff keeps 84.6% of the original correct readings. It leaves 4,666 positions unlabelled. Its 94.99% precision applies to 65.9% of the panel. Among the emitted codes, 5,656/5,982 match EVOBC labels, 1,318/1,397 match Hanziyuan and 1,608/1,656 match OBIMD. The six unknown-character errors are in EVOBC.

## A scalar was enough

A logistic layer trained on 8,521 admitted development drawings used 48 measurements of prototype match, class uncertainty and sensitivity to one-pixel translations. A separate 4,655-drawing calibration split set both thresholds. The learned layer gained 234 correct decisions and lost 214 against the original confidence ranking at matched coverage. Resampling the 3,432 true characters in pairs gave a 95% interval of −23 to +64 correct readings for that difference. Under the [decision rule](plan.md), the simpler alternative wins. The conservative mode only compares the existing joint score to 0.73171109. It adds no parameters and requires no additional pass through the eye.

The [test freeze](freeze.json) used CPU scores for the five translated views. Two top predictions differed from the original GPU output. One was originally admitted. An unstable winner cannot acquire a new code. The published [results](result.json) include the original GPU decisions for the simple threshold. We reconstructed all 13,701 original drawings through both the native and partner address systems and the plain PNG carrier. All returned byte-identical RGBA glyphs. No partner language weights were used in this test.

The aggregate error on the original panel motivated this intervention, so this is a reused evaluation. In a photographed document, deciding that a region even contains one sign requires [another model](../../isolation/README.md). The table scores the isolated character decision.

[Prediction code](../../../../radial/stream_readability.py) · [Fit and freeze](../../../../research/fit_stream_readability.py) · [Pairing and replay](../../../../research/score_stream_readability.py) · [Live layer](../../../../radial/stream_uncoded.py)

## After automatic page and sign routing

We [applied](applied.json) the selected threshold to every output in the original CPU camera ledger, and [checked](../../../../research/check_stream_uncoded.py) fresh calls on 27 first occurrences across sources and outcomes. Automatic routing had produced 12,866 single-sign readings over the 13,701 historical drawings. Of these, 9,034 survive, including 8,581 correct. The remaining routes contribute 21 exact strings. Keeping the doubtful regions as pictures removes 2,268 incorrect assignments and 1,564 correct ones. The count with exact text across the whole pipeline falls from 10,166 to 8,602. Six unseen characters still receive single-sign codes. On 1,958 simulated camera changes, the rule removes 343 mistakes and 263 correct readings. On 1,598 modern controls it suppresses one wrong historical label, preserving all 1,572 exact strings.

Use `KeepInk.attach(agent, card).see(image, question)` in the [unified model](../../../../radial/stream_unified.py). The second return value records the decisions on the source and the question, with image hashes. This policy acts only when the underlying camera has actually delivered an isolated historical sign. An abstention carries the entire original image. A language model can still misinterpret a picture or answer incorrectly.
