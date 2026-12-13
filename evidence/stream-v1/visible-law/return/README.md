# What survives a change of picture?

| Preview during decoding | Original pixels in the returned stream |
| --- | --- |
| ![Displayed mark](preview.png) | ![The 144 × 195 rectangle returned by the writer](returned.png) |

We changed one picture in an article about 山, mountain. The new picture
was a seal form catalogued as **櫅**. No transcription accompanied the
replacement. The writer repeated the English note and the pronunciation
for the old article. It returned this other character under the old
caption. The [edition check](../source/) detected the discrepancy.

The [recording](../browser.json) gave the input, the stream before code
readback and the visible answer separate identifiers. All three carry the
same 144 by 195 rectangle with the same RGBA bytes. The preview comes from
the 13th decoding step. The full image is the sixteenth mark. It has no
text label inside any of these three streams. It can be stored or returned
to the model directly. The [extraction](../../../../research/archive_stream_visual_return.py)
checks the public photograph against those three events and releases only
that rectangle and its preview. [Pixel receipt](receipt.json)

This is a deliberate intervention on a familiar request. A faithful copy
can give a false attribution. It does not establish recognition of the
sealed character.

The original photograph comes from Kyoto University's 1873 Chen Changzhi
edition of the *Shuowen jiezi*, [Seal Character Dataset, TE00039](https://codh.rois.ac.jp/tensho/book/TE00039/),
NIJL and CODH/DHII, [dataset record](https://doi.org/10.20676/00000390).
The [original JPEG](https://github.com/lachlanchen/ImagizedLanguageModel/blob/main/references/evidence/seal_radical_assessment/specimens/33ebc1b6696e0f1685fa352682c7533b9e7a58826f803f3f2df634661fd89b2f.jpg),
lossless PNG of the decoded pixels and resized preview are licensed
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
