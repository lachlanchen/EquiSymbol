# A camera for dense print

On 169 test pages of one encyclopedia the same [reader](../pairs/) located the year and the printed name in the requested order for both questions on **624 of 630** familiar question pairs, up from 546. We changed how the page is divided into glyphs. The trained parameters and decoder stayed fixed.

This is a repeated comparison on the same 315 people. Each contributes one English pair and one Chinese pair. The questions follow two training patterns. Changing those patterns lowered the new score to **312 of 630**. In particular, “When was X born?” still failed for every person. The reader returned both fields in reverse order for 312 people. Questions in Chinese about the birth year retained both fields in the right order for 312. Page analysis and interpretation of the question can fail independently.

## Why a local measurement helps

Lines in separate columns can start at different heights. Summing over the whole page can then flatten the periodic signal. On weak or implausibly sparse profiles we measure ink in eight strips along the writing axis, compare periodic structure in both orientations and pass the measured spacing to the existing layout analysis. No subject, reference or page metadata enters the choice. The [protocol](protocol.md) specifies the thresholds and qualification rule.

On the [training pages](fit.json), reachable pairs increased from 1,211 to 1,384 among 1,385 subjects. We then [sealed the held layouts](pages.json). The camera changed 30 of 150 development and 24 of 169 test pages, with no fallbacks. Among the development subjects, reachable pairs rose from 244 to 291 of 292. On test the count rose from 275 to 314 of 315. Reachability uses the reference geometry to check whether any legal pair could hit both fields.

## What changed under the frozen reader

| Measure | Development, previous → local | Test, previous → local |
|---|---:|---:|
| Both question orders right, familiar | 486 → 580 / 584 | 546 → 624 / 630 |
| Both fields in order per question | 972 → 1,162 / 1,168 | 1,092 → 1,248 / 1,260 |
| Both fields with complete reference centers and date isolation | 936 → 1,118 / 1,168 | 1,068 → 1,220 / 1,260 |
| Both refusals on absent subjects | 1,164 → 1,163 / 1,168 | 1,256 → 1,256 / 1,260 |
| Both question orders right, changed wording | 242 → 289 / 584 | 273 → 312 / 630 |
| Both fields in order, changed wording | 726 → 866 / 1,168 | 818 → 935 / 1,260 |

A field must cover the required proportion of its printed region under the original geometric test. These scores measure location and ordering. They do not establish that a crop can be transcribed, that an isolated name is a biography, or that these results extend to other editions.

In 10,000 paired bootstrap samples of connected page groups, the gain on familiar pairs was 16.10 percentage points [9.69, 23.41] in development and 12.38 [7.49, 17.88] on test. There were 94 and 78 gains respectively and no losses on this endpoint. Erasing the name or blanking the question left zero familiar joint hits. The development refusal difference was −0.086 points [−0.275, 0], with one additional error. The test difference was zero. Both splits meet the registered criteria for an optional camera.

## Computation and reproducibility

The new pass processed 2,733,005 cells across the two splits versus 2,362,219 before. Measuring 319 layouts and processing the affected images took 138.65 s on one CPU, excluding file readback, extra controls and the 13.46 s for affected feature tables. It reused the unchanged predictions except for one rerun per split. The [GPU phase](freeze.json) took 46.73 s inside the producer, including 25.12 s of score storage, on one RTX 4090 D. Its measured board interval used 3.986 kJ including other board activity. Neither time is a speedup estimate.

In the first attempt a byte comparison on derived probabilities stopped at the first unchanged development control, before grades. Its compressed score file matched the original exactly. The rerun required identical compressed logits, decisions, pixels, independent probabilities and raw joint scores, and checked the grouped reductions within the earlier audit tolerance. Parallel addition can change the last bits of these reductions. The largest control probability difference was 1.19 × 10⁻⁷. The [independent CPU replay](verified.json) checked all 1,606,656,050 new or repeated score entries and original image strips. The [analysis](result.json) checks each geometric decision by a second implementation and rederives denominators from individual events. It preserves all 19,424 requests, both decode rules, erased questions and refusals.

Use Node 22 and the [paired reader files](../../../../../../models/glyph-stream/pairs/) from the source checkout. The input can be a page photograph. Keep the reader and its question glyphs on the same installation.

```python
from pathlib import Path
from radial.ilm.paired import Reader
from radial.ilm.texture import DenseInput

reader = Reader.load(
    "models/glyph-stream/pairs/independent.safetensors",
    "7a4f31ab5dde1b994dc6f78b42c8005763ade49c2e097549c2c2220c9cd61703",
    layer=DenseInput(press="trained"),
)
page = reader.page(Path("page.png").read_bytes())
pair = page.ask("Find the year for Hypatia.", together=False)
```

The print sample, reference fields and output pixels taken from the book stay private.
