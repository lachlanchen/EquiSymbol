# Read a book page and prepare another view for learning

Give the model the unmarked photograph. `BookInput` uses the trained [phase filter](../../column-phase/) on the whole page to find a direction, lines or columns and individual crops. It keeps the measured order and copies the original colours into a glyph stream. It runs locally with [these Python libraries](../../../../requirements-ink.txt), Node 22 and the [book edition](../../../../docs/book.html) in the repository. Only the two authenticated numeric assets come from that HTML file.

```python
from pathlib import Path
from radial.ilm.paper import BookInput
from radial.ilm.language import Model

layer = BookInput()
net = Model(layer=layer)
photo = Path("page.jpg").read_bytes()
page = net.stream(photo)
answer = net.read("Which city is described?", page)
Path("answer.html").write_bytes(answer.sheet())
print(answer.origin)
assert answer.copy.apply(page).visual == answer.visual
```

A reply to a photograph can consist entirely of unnamed pictures. The selected boxes refer to the full photo after EXIF orientation. The default answer selector must choose a span and can pick the wrong one. The example above illustrates the API. The experiment below measures locations in the input. It does not grade answers to questions.

For fine detail, [local pairing](local/) can retain the middle of a line even if its ends differ. It matched individual marks more often on four familiar test panels and produced more conflicts than the quarter-cell rule.

## Prepare pages without transcripts

```sh
python -m radial.ilm.recut pages/*.jpg --output paired
python -m radial.ilm.train paired/pages.jsonl --output adapted --batch 2
```

The [preparation command](../../../../radial/ilm/recut.py) cuts each automatically detected line two ways. One tracks an angle and the other counts the amount of print along a line. If a single block appears as several cells under the second measurement, both views can still teach against a shared physical region. The [matching rule](geometry.md) uses no learned parameters. It keeps the order and requires intersection over union of at least 60% along the reading axis. Every training group has one vote. Large pages split into examples of at most 959 cells per view. A split cannot cut a group in half.

The file `geometry.json` gives the original boxes, file digests, omissions, counts and sizes. `pages.jsonl` indexes paired pictures in two sets of portable HTML files. Keep those files private for restricted material. The [learning command](../adapt/) reads the measured page pixels, predicts masked visual representations and supports checkpoints. Supplying no question trains on full representations. Performance after adaptation needs a separate answer test.

On the [public *Tsurezuregusa* page](https://lachlan.lazying.art/EquiSymbol/book.html?lang=en&sample=leaf), the two measurements yielded 87 and 90 units in 11 columns. The [test](../../../../tests/test_ilm_paper.py) traced 76 and 79 of those units into 60 matched groups, and verified every returned crop against the original photograph. Tarin Clanuwat, [Old Movable Type Dataset](https://codh.rois.ac.jp/omt/dataset/), National Diet Library, ROIS-DS CODH, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The model returns cropped portions of the scan.

## Measured agreement on 287 pages

The [predefined comparison](protocol.md) **failed the cross-book criterion**. The quarter-cell rule rejected 421 of 4,305 measured bands on the English test pages, even where the two readings agreed elsewhere on the line. Coverage fell. On the Japanese and two Chinese panels, consistent groups covered more reference positions. This test reuses earlier material. The twelve Chinese leaves appear under five imaging conditions each.

For each proposed group we collected the centres of the original reference marks that fell inside its crops in each reading. The sets must be identical and nonempty for a hit. Coverage counts distinct reference addresses in these hits divided by all reference addresses. Each page has equal weight. The interval compares the quarter-cell rule to retaining only lines with the same count, using 10,000 paired resamples of source leaves.

| Material | Pages | Quarter-cell | Exact cut | By index | Same count | Difference in percentage points (95%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English dev | 32 | 91.04% | 0.14% | 99.41% | 98.51% | −7.47 [−9.91, −5.37] |
| English test | 33 | 89.59% | 0.13% | 99.44% | 97.73% | −8.15 [−9.94, −6.39] |
| Japanese dev | 34 | 97.56% | 9.78% | 97.80% | 95.62% | +1.93 [−0.70, +5.14] |
| Japanese test | 68 | 98.00% | 7.77% | 95.67% | 93.15% | +4.85 [+2.99, +6.83] |
| Chinese horizontal | 60 | 100.00% | 27.46% | 50.51% | 32.81% | +67.19 [+64.05, +70.41] |
| Chinese vertical | 60 | 98.57% | 26.97% | 98.43% | 96.81% | +1.75 [+0.47, +3.24] |

**A consistent group may contain several marks.** For horizontal Chinese, 906 groups located a single reference, compared with 1,194 by index. Another 488 consistent groups spanned multiple marks. The Japanese units are printing blocks. The English reference union covers only indexed lines of John Ayto's *Word Origins*. In all, 187,819 groups contained no reference centres in either view, 110,568 held the same single reference, 3,873 held the same multiple references and 19 had conflicting sets. These numbers measure agreement of crops. The original book layouts, withheld labels and output distribution matter.

The [stand-alone replay](../../../../research/check_ilm_paper.py) recovered every rectangle in both automatic readings and verified all 365,000 phase and 364,859 rate crops against original RGBA planes. The learner could form 589 unlabelled chunks on those pages. We did not train on them in this comparison. The one-core replay took 151.2 seconds with 639,971,328 peak cgroup bytes and no swap. The median two-view scan took 326 ms per page including Node startup. See the [per-page counts](pages.jsonl.gz), [comparison with disagreement rates](result.json) and [original segmentation criteria](../../column-phase/).
