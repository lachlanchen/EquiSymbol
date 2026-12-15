# Measuring where one printed mark ends

We tested a learned clock on a line of print. It predicts an angle, wrapping once per cell. A second head predicts the density to integrate along the line. A third method looks at the projected ink. All three choices operate on the picture before the mark has a name. See the [fixed question](design.md), [network](network.md) and [comparison](freeze-plan.md).

The [terminal fit](fit.json) ran 16,384 updates on a single RTX 4090 D in 146.9 seconds. It used all 22,642 admitted training lines, augmented lines and other image strips. The network had 34,628 trainable parameters. Folding its filters produced 34,276 coefficients in 137,104 bytes. A missing linker on the launcher path stopped the first packaging attempt before any page ran. The second invocation used the installed Rust linker with exactly the same fit. The [prediction archive receipt](freeze.json) covers all 287 development and test pages. The [assessment](result.json) replayed the actual page hashes and every proposed crop.

An eligible match must cover the centre across the line and reach at least half intersection over union along the reading direction. We count a maximum one-to-one set. Page F1 gives equal weight to each page within the book. Giving a line location supplies its direction and crop, without supplying cell count. Automatic segmentation must find the bands and direction from the entire page.

The English test includes 1,432 lines and 61,711 cells on 33 pages of John Ayto’s *Word Origins*. Internal spaces and punctuation count. The proposed boxes on these previously studied pages count within the indexed bands. The Japanese test uses 680 columns and 7,482 printing blocks on 68 pages of *Tsurezuregusa*. We count the whole page, including 2,897 blocks containing several characters. Cutting one block does not imply reading the individual characters inside it.

## Page measurements

| Edition | Line coordinates | Phase | Rate | Projection | Phase minus rate, 95% | Phase minus projection, 95% |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| English | Supplied | .999990 | .999890 | .938154 | [0.000, 0.030] | [5.879, 6.502] |
| English | Inferred | .999948 | .983459 | .938730 | [1.217, 2.095] | [5.818, 6.443] |
| Japanese | Supplied | .990093 | .963559 | .608865 | [2.050, 3.289] | [36.639, 39.625] |
| Japanese | Inferred | .974176 | .947139 | .600882 | [2.119, 3.365] | [34.246, 39.636] |

Intervals are percentage points from 10,000 paired resamples of physical pages for English and the 34 distinct leaves for Japanese. Both sides of a Japanese leaf stay together. All four lower endpoints for inferred lines exceed zero. The four tests with supplied coordinates fall short as a group. On the English material the lower endpoint against the rate head is zero.

* On the English full inputs the reader located 61,705 of 61,711 annotated cells and made one unmatched proposal inside the scored bands. There were another **115,376 proposals outside the bands**. Those are ungraded, so these measurements cannot establish full-page precision. In all, 1,426 of 1,432 annotated lines were recovered in order. With supplied lines, one cell was missed.
* On Japanese pages it found 7,324 blocks, including 2,873 of the 2,897 multi-character blocks. All 7,460 proposals counted. It recovered 574 of 680 whole columns in order. A stricter two-dimensional half-overlap condition admits 7,292 matches.
* The original automatic camera, given the same pages without the browser length cap, scored zero mean F1 in each book. It grouped large stretches of print together. It returned between one and 115 boxes per English page and between one and 17 per Japanese page. Projection on the **new layout** is a much stronger control.

## Transfer and deployment

On the separate Chinese renders the vertical pages averaged .991359 for automatic phase and .889639 for projection. Horizontal two-column pages averaged .864605 and .948530 respectively. There were only 24 completely ordered phase runs out of 240 on those horizontal pages. Supplying coordinates lifted phase to .990945. Even in the upright group it fell from 48 complete runs out of 48 to four with inferred bands. These are previously studied, mechanically altered renderings. Transfer to unfamiliar Chinese books or handwritten pages remains unestablished. An optional [book inspector](../page-encoder/scroll/book/) preserves the crops and the earlier route.

The [page records](pages.jsonl.gz) contain paired counts. An independent recount read 287 pages and recovered all means and pooled counts of matched cells and complete runs in 16 groups. A single CPU processed the two views of all inputs, including the alternate cuts, geometry checks and image digests, in 74 seconds. This is an archive measurement. Browser time depends on the input. No text was decoded to choose a boundary.

The vertical printing blocks come from the [Old Movable Type Dataset](https://codh.rois.ac.jp/omt/dataset/), second edition, [DOI 10.20676/00000416](https://doi.org/10.20676/00000416). 『古活字データセット』（カラーヌワット・タリン作成／国立国会図書館所蔵）, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Tarin Clanuwat compiled the material distributed by ROIS-DS CODH from the National Diet Library [historic printing](https://dl.ndl.go.jp/pid/2544701). We normalized and segmented copies for measurement. No English book pixels are distributed.

The [Lean calculations](../theory/column-phase.json) explain why a bounded angle error need not accumulate over a long line. They assume every consecutive change, including error, stays below half a turn in magnitude. A missed turn can leave a persistent offset. The theorem supplies no accuracy guarantee for the learned field.
