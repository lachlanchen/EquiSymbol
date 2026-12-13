# Searching a manuscript with an unnamed sign

A user can select a sample from another scanned leaf, upload one drawing or type a character. The reader cuts the target page, compares the sample with the resulting pictures and returns **every selected occurrence in page order**. The answer can be empty. Each returned item retains the original pixels, even when the system has no way to spell it.

[Open the workstation reader](http://127.0.0.1:8180/pages) · [Model](../../../../../radial/stream_concordance.py) · [Search interface](../../../../../radial/stream_search.py) · [Earlier neighbor reader](../context/)

## What worked

The test covers 112 leaves from three Hán-Nôm works. Each of 2,660 requests has both a sample from another leaf and a typed condition. The page labels define the intended set. For a correct answer every address must be present and no others may be returned. We counted missing query images as failures even for an empty answer. The two inputs were unavailable 21 and 119 times respectively. Each column below gives the number of completely correct sets.

| Cue and method | Absent / 888 | Once / 888 | Repeated / 884 | Total / 2,660 | Mean of three rates |
|---|---:|---:|---:|---:|---:|
| Another leaf, handwriting cosine | 792 | 527 | 401 | 1,720 | 64.63% |
| Another leaf, local | 765 | 586 | 452 | 1,803 | 67.76% |
| **Another leaf, page context** | **712** | **635** | **541** | **1,888** | **70.96%** |
| Typed, handwriting cosine | 826 | 331 | 193 | 1,350 | 50.71% |
| **Typed, local** | **763** | **407** | **290** | **1,460** | **54.85%** |
| Typed, page context | 751 | 471 | 339 | 1,561 | 58.65% |

The two bold methods were selected on 595 development queries from 25 leaves. For typed prompts, the local scorer led by 3 units out of 23,400 in the calibration objective. Its advantage reversed on test. The released choice remains local. Against the selected fixed comparator, the gain was **6.33 percentage points** for the other-leaf sample (paired 95% interval 4.93 to 7.70) and **4.15** for typing (2.63 to 5.62). For the other-leaf sample, adding page context to the local scores gained 3.21 points (1.97 to 4.41). We resampled leaves within each work 10,000 times.

**Check visually before using a hit.** With the sample from another leaf, the contextual scorer gained 140 complete sets on repeated signs over handwriting cosine, but returned at least one spurious hit on 173 absent queries versus 93. Typed local search returned 92 spurious sets versus 29. Positive-query micro F1 was 84.82% and 65.75% for the two selected methods. The other-leaf result ranged from 50.46% to 76.41% by work. The sample deliberately balances empty, single and repeated targets. These intervals describe variation among pages in the selected works. They cannot predict the rate in a new collection.

Of 600 requests outside the recognition table, other-leaf search recovered 435 sets and typed search recovered 260. The reference labels here have Unicode identifiers. Finding the right ink does not establish the identity of an unrecorded character, its history or its pronunciation. The pages have appeared in earlier geometry and reading studies, with 66 queries overlapping the earlier single-occurrence evaluation. Individual materials, queries and case results stay local.

## How the decision is learned

The detector and the two optical encoders stay fixed. The new networks compare a pair of pictures in feature space and after small shifts of the ink. The local model has 8,689 parameters. The contextual model has 16,049 and also sees the distribution of the current comparisons, including the strongest rival. Reordering the candidates reorders the predictions. Each site gets an independent logit. The training loss also rewards the correct set in competition with an empty option. A single maximum could never recover two distinct positions with identical ink. The Walsh transform carries the field of scores through the shared symbol representation. It gives no additional parameter saving here.

Both networks saw the same 393,216 training requests from 197 leaves in eight works, over 4,096 updates on one RTX 4090 D. The fit took 35.0 seconds and peaked at 520 MB allocated device memory. These costs exclude training the inherited components. The two new weight files add 100,128 bytes.

The [threshold argument](../../../../../research/formal/StreamConcordance.lean) shows why a finite sweep suffices. Given any cut, raise it to the smallest positive score among previously correct nonempty sets. If there is no such set, raise it above every score. Every formerly correct set stays correct. The [Lean check](../../../theory/concordance.json) includes a separate transfer result. If the change in a score is strictly smaller than its distance to the cut, the decision survives. We [checked this in integer units](transfer.json) at all **1,020,276** returned score positions. The smallest margin was 0.00022155, above the maximum observed change of 0.00007535. This certifies the measured port, including erroneous decisions.

## Local use

The research build needs the local detector, two encoders, outlines and trained search weights. With these assets present, open the page reader with the additional `--find-glyphs` option. Choose a sample and select **查找全页同形字**. The separate question box still asks for one sign or its neighbor. Positions on the screen and in PNG filenames start at 1. API positions start at 0.

```sh
python -m radial.stream_search leaf.png --other source.png --at 7 --out hits
python -m radial.stream_search hits/page.eqg --cue drawing.png --out drawn
python -m radial.stream_search leaf.png --typed 山 --out typed
```

The command writes the page, cue and answer as `.eqg` streams, a preview of the cue, one original PNG per hit and `result.json` with positions, scores and the cut. The exported answer can also be empty. For several queries on the same sheet, prepare the page once.

```python
from pathlib import Path
from radial.stream_search import Finder

reader = Finder.load()
sheet = reader.prepare(reader.read(Path("leaf.png").read_bytes()).glyphs)
other = reader.read(Path("source.png").read_bytes())
hits = reader(sheet, other.glyphs.cells[7])
for position, glyph in zip(hits.positions, hits.answer.cells):
    glyph.original().save(f"result-{position + 1}.png")
```

The [CPU replay](serving.json) started from each scan and reproduced all 22,134 detected positions. For all 5,180 usable inputs it reproduced the GPU positions and output pixels, including 2,172 empty files and 5,011 returned glyphs. All 222 additional single-query checks agreed. On one CPU core, median cutting time was 0.367 s per leaf, feature preparation 2.75 s, and search on a prepared leaf 26.5 ms. These are separate timings. Browser transfer and page display add work.

[Source rules](sources.md) · [Reservation](reservation.json) · [Training and test plan](plan.md) · [Fit](fit.json) · [Calibration](calibration.json) · [Recorded predictions](freeze.json) · [All scores](result.json) · [Independent recount](verification.json) · [CPU replay code](../../../../../research/replay_stream_search.py) · [Margin check](../../../../../research/verify_stream_port.py)

## Source credits

[Hán-Nôm annotations](https://huggingface.co/datasets/Aerbote88/nom-ocr-data/blob/e1a8556de738a7d3262152429594b036fc854996/README.md) by Albert Errickson under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Vietnamese Nôm Preservation Foundation digitization of works from the National Library of Vietnam, Thắng Nghiêm Temple and Phổ Nhân Temple, with digital stewardship by Columbia University Libraries. EquiSymbol uses crops and constructs new matching queries. Retain upstream terms and the noncommercial research restriction on the handwriting model.

The Chinese handwriting data set is provided by Dept. EECS, Southern Taiwan University of Science and Technology. We wish to express our gratitude for their contribution.
本論文所使用之中文手寫字集，由南臺科技大學電子系所提供，謹此一併感謝。
