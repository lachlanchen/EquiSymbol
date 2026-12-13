# Recognizing historical print from the shapes of its strokes

In four groups of Hán-Nôm pages, the same reader recovered **17,032 of 22,032 signs** after learning from printed impressions, up from 13,132. We counted missed locations as errors. The detector produced 22,134 crops, of which 21,912 matched single reference signs in reading order. The adapted encoder uses the same 908,352 weights and the same [32,697 type specimens](../) at inference. Only the values of the weights changed. Every recorded crop is still available when the reader has no plausible name for it.

| Measured on all 112 pages | Before | After | Newly right | Newly wrong |
|---|---:|---:|---:|---:|
| All 22,032 positions | 13,132 | 17,032 | 4,400 | 500 |
| 4,822 supplementary character positions | 1,839 | 2,871 | 1,160 | 128 |
| 1,067 of these positions whose characters were absent from the 197 training pages | 379 | 468 | 158 | 69 |

Supplementary here means encoded above U+FFFF. All 468 successes in the last row had examples in type. Of the 4,822 positions, **390 had no address in the bank**. They yielded no correct names. These observations distinguish transfer to a new impression from recognizing a form that has never had a labelled example.

## A page is more than a list of boxes

On the complete reading sequence the edit count fell from 9,056 to 5,151 for 22,033 normalized reference characters. The separate location test above uses single-sign annotations. The mean character error rate with equal weight for each group fell from 44.70% to **20.44%**. Error fell in all four groups. Resampling the four groups in pairs gave an interval of 13.69 to 34.84 percentage points for the reduction. The same pages had served in earlier experiments. One group contains only a single page, and no page was entirely correct.

| Pages | Reference characters | Edits after training | Supplementary positions right |
|---:|---:|---:|---:|
| 22 | 3,490 | 583 | 245 / 364 |
| 71 | 13,805 | 3,580 | 1,807 / 3,198 |
| 18 | 4,456 | 937 | 759 / 1,177 |
| 1 | 282 | 51 | 60 / 83 |

The [predeclared comparison](design.md) pairs each visual input with one address from a fixed set. [Training material](materials.json) comprised 24,753 real impressions and 56,379 type specimens. The encoder made 8,192 updates on 2,097,152 draws with replacement. The [single 4090 D fit](fit.json) took 99.68 seconds and peaked at 1,069,478,400 bytes of allocated device memory. This excludes preparation and reading. [Development](validation.json) on 25 separate pages selected the same relative offset as before. We [froze every reading](freeze.json) before [scoring](result.json). An [independent recount](recount.json) recovered all transitions and found no matching training crops by central-view bytes.

## When to show a name

The development threshold left just 115 names visible among 22,134 crops. Of those, 114 were correct, including all 94 supplementary readings. That preserves too few of the 2,871 available successes to justify automatic labels. The studio offers the trained readings for inspection. Images remain visible independently, including on the [187-crop browser check](browser.json) where the threshold disclosed no names at all. This experiment measures shapes and reading order. It cannot establish a reading's pronunciation, history or sense.

See [pages, transcription conventions and reuse terms](../../material.md) and [type sources](../sources.json). The public results exclude private scans, transcriptions, font specimens and local weights.

The [subsequent calibration study](confidence/) separates alignment and recognition. It shows 12,869 labels with the original pictures still available. The command below reproduces the earlier policy.

## Read a whole page or reopen a glyph stream

On a workstation with the trained files, supply an upright page of vertical print. The layout model proposes the locations and their reading order. The same command accepts its unlabelled `page.eqg` directly.

```sh
python -m radial.stream_nom_page page.png --out reading --lang en \
  --verified fce5fa211a287f042fea7363e032be87dc4ee964e483119989ca81e11a72fbc3
```

Open `reading/ink.html` locally. The file carries each crop as its own RGBA image. Two independent controls show readings and reveal uncertain candidates. `readings.json` retains the page rectangles, the address packet, confidence margins and the original stream fingerprint. In the studio, open `/pages`, load a page and use the same two controls. The unlabelled stream can enter the model again with every reading hidden. See the [browser and command-line check](browser.json).
