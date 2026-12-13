# A second line for the proposed character

On a page of Hán-Nôm, a reader can recognize the space occupied by a sign without knowing its name. Across the same 112 pages, the [page detector](../) localized 4,808 of 4,822 supplementary characters in order. The old transcription contained zero correct readings at these positions. Adding type specimens gave **1,839 correct readings out of 4,822**, while preserving the original page crops. This is a reading of historical shapes, with no account of what the words mean.

[Training the same camera on historical print](adaptation/) subsequently raised this to **2,871 of 4,822** supplementary positions. The earlier fixed reader remains available below.

## What made the difference

We kept the 908,352 weights of the camera fixed and used a separate 128-coordinate direction for each possible character. [Development pages](choice.json) chose the smaller expansion, with 10,937 added rows. Its first 21,760 rows used the original directions. The query supplied no character code. The winning row passed through the EquiSymbol channel before the final lookup. Shifting the new rows by one address retained the number of candidates and destroyed every supplementary success. The larger bank covered four more supplementary locations but returned fewer correct readings.

| Visual reference | All exact / 22,032 | Supplementary / 4,822 | Supplementary absent from the 197 training pages / 1,067 | Mean character error |
|---|---:|---:|---:|---:|
| Previous alphabet | 11,404 | 0 | 0 | 52.22% |
| 32,697, selected | 13,132 | 1,839 | 379 | 44.70% |
| 32,697, blend old and new faces | 12,832 | 1,876 | 389 | 45.42% |
| 89,110 | 12,565 | 1,170 | 243 | 46.52% |
| 89,110, blend | 12,245 | 1,185 | 246 | 47.48% |
| Selected, uncompressed | 13,131 | 1,841 | 379 | 44.69% |
| Selected, shifted rows | 11,221 | 0 | 0 | 53.00% |

The old alphabet lost 183 exact readings on previously covered characters when new competitors entered. The expanded set added 1,911 exact readings on positions outside that alphabet. A training-page absence still permits a matching printed example in the new bank. Of 4,822 supplementary locations, 4,432 had a label in the selected bank. The uncompressed comparison changed 87 decisions among 22,134 proposed crops.

The table counts each publisher location once and includes misses. It reports normalized edit distance separately, averaging the rates for four book groups with equal weight. Their error rates fell from 37.02%, 46.53%, 65.06% and 60.28% to 32.38%, 37.63%, 58.08% and 50.71%. An empirical 95% interval from 10,000 paired resamples of the four groups gave 5.71 to 9.23 percentage points saved. This describes sensitivity to these four groups. We used the same pages as the earlier test. Text normalization produces 22,033 reference characters for the edit measure, alongside 22,032 annotated locations for exact matching.

## Why readings start hidden

The confidence filter retained only 228 labels, 222 correct counting unmatched crops as errors. It got 143 of the 144 labelled supplementary positions right. That retained only 143 of 1,839 correct suggestions. This fails the requirement to keep at least half. In the workbench the reader can request the selective readings, expand to all candidates or hide both. In every case the original images remain in the stream.

The 32,697-row file occupies 4,293,807 bytes with the alphabet. The reconstructed floating point directions alone occupy 16,740,864 bytes. A one-time CPU pass through 115,402 type specimens took 1,052 seconds. On one CPU core the combined comparison on 112 pages took 425 seconds including 348 seconds to read the crops and 6.22 seconds to search the selected bank. The earlier automatic layout had already run. This timing includes its page checks and excludes a fresh layout pass.

Sources include [Albert Errickson’s Hán-Nôm scans and annotations](https://huggingface.co/datasets/Aerbote88/nom-ocr-data/blob/e1a8556de738a7d3262152429594b036fc854996/README.md) and [Nôm Na Tống 5.20](https://github.com/nomfoundation/font/releases/tag/v5.20). See the [page split and source rights](../material.md), [type specimens](sources.json), [study design](plan.md), [matching rule](comparison.md), [sealed readings](freeze.json), [location counts](result.json) and [independent replay](recount.json). The source scans, local model files and rendered plates remain outside this release.

## Read a whole page or reopen a glyph stream

On a workstation with the trained files, supply an upright page of vertical print. The layout model proposes the locations and their reading order. The same command accepts its unlabelled `page.eqg` directly.

```sh
python -m radial.stream_nom_page page.png --out reading --lang en \
  --verified 77e6ef0bfa84ef51e37e1b0e3e5525b414c14590c706016a3be03df43be02dd9
```

Open `reading/ink.html` locally. The file carries each crop as its own RGBA image. Two independent controls show readings and reveal uncertain candidates. `readings.json` retains the page rectangles, the address packet, confidence margins and the original stream fingerprint. In the studio, open `/pages`, load a page and use the same two controls. The unlabelled stream can enter the model again with every reading hidden. See the [browser and command-line check](browser.json).
