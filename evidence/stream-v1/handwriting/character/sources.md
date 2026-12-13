# Preparing a common character inventory

The [source plan](materials.md) admits 488,508 distinct training drawings of 24,956 single characters. It also admits two development sets. Every development character has a training reading. The handwriting set measures a new recording of a familiar character. The typeface spans familiar characters in one unseen hand.

| Source | Training shapes | Different readings in training | Development |
| --- | ---: | ---: | ---: |
| [Historical catalogue](../../heritage/) | 249,524 | 12,480 | — |
| [NCCU](../) | 17,535 | 4,128 | 2,292 |
| [Brush typefaces](fonts.json) | 20,289 | 6,763 | 6,763 |
| [GuanGeKai](https://github.com/wainshine/guangeti) | 10,900 | 5,535 | — |
| Printed reference | 190,260 | 21,760 | — |

The printed inventory lost 142 repeated outlines and 16 with conflicting readings. Every retained bitmap has a unique normalized outline in the combined inventory. Shape identity here means equality after centering, downsampling to 32 × 32 and thresholding. Very similar shapes can still fall in different sets. The original images are kept separately.

[Preparation](../../../../research/stream_brush_data.py) took 29.3 s. A separate [replay](../../../../research/check_stream_brush_data.py) recovered all 497,563 original training and development addresses and verified their labels and normalized shapes. The first two examples per source and style showed 30 upright tiles including compact dot-like and one-stroke forms. No outline matched the 7,020 [reserved evaluation images](../transfer/preparation.md). The exposure check compared only digests. It supplied no image, character or class frequency to learning. See the [portable receipt](preparation.json) and [independent checks](verification.json). The portable receipt replaces the machine-specific source path by a path relative to the repository and records the original hash.

The [acquisition script](../../../../research/stream_brush_fonts.py) fetched 20,053,370 bytes across four original typefaces and their four Open Font License files. The [manifest](fonts.json) identifies each author project, upstream commit, byte count, Git object and SHA-256. The earlier historical training data, [NCCU notice](../NCCU-LICENSE.txt) and [typeface inventory](../../ancient/reading/sources.json) retain their individual terms. No original font, private image or individual response is distributed in this report.
