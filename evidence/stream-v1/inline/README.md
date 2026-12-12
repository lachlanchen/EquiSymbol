# Inline drawings in 《甲骨文小字典》

An ordinary printed 日 was among the false detections. A missed picture could itself be a modern type variant. These pages test where an editor used a bitmap inside running text. A Unicode reader could correctly name a character and still erase its particular drawing.

The detector found 49 of 56 embedded pictures in the main held paragraphs. It added 25 unwanted crops. **The automatic switch failed.** Seven of 45 ordinary paragraphs received at least one spurious picture. The registered limit was four. F1 was .754, below .80. Its paired difference from the line camera was +.117 with 95% interval [−.029, +.263]. The interval against the next paragraph was [+.631, +.844]. The [development rule](selection.json) fixed the threshold at .321917. No test threshold was selected.

| Layout | Pictures | Matches | Extra crops | F1 | Clean cuts | Exact positive layouts | Negatives with a crop |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard paragraphs | 56 | 49 | 25 | .754 | 47 | 31/45 | 7/45 |
| Same paragraphs in black and white | 56 | 51 | 51 | .646 | 46 | 25/45 | 14/45 |
| Different print face and width | 56 | 39 | 90 | .422 | 37 | 10/45 | 25/45 |
| Publisher layout through MuPDF | 93 | 77 | 745 | .168 | 47 | 3/71 | 67/71 |

The first three rows share the same drawings. The last includes overlaps with development and other page elements. It is a separate application, with no independent replication implied. The 45 positive test paragraphs contain 36 different rasters in 35 disjoint groups. Text from 42 positives and all 45 negatives had previously entered the language collection. The detector learned from [73,728 generated training patches](fit.json) of Chinese Wikipedia text and inserted shapes, including 63,297 image boxes. It saw no pages from this book in training. Its 94,773 parameters took 1,391 seconds on one CPU core. On 472 evaluation pages the median was 55 ms to find the centres and 295 ms for the original optical reader.

The [line camera](../capture/README.md) recovered 36 pictures with 21 extras on the main layout. The [trimming control](sensitivity.md) recovered 39 with 17 extras. The ink criterion asks for ≥95% of the target foreground with ≤10% foreign foreground, assessed separately from the one-to-one overlap and reading-order scores. All 74 proposed crops on the main layout retained their exact source pixels through the temporary alphabet and binary transport. A correct return channel can faithfully return the wrong region.

For provenance see the [design](plan.md), [source counts](sources.json), [frozen predictions and costs](freeze.json) and [all outcomes and paired intervals](result.json). The public implementation includes the [detector](../../../radial/stream_inline.py), [mixed reader](../../../radial/stream_paragraph.py), [training](../../../research/train_stream_inline.py), [emission](../../../research/emit_stream_inline.py) and [scoring](../../../research/grade_stream_inline.py). The book, transcriptions, page images and individual answers remain local. The release keeps the unmodified capture path. A follow-up should distinguish the raster texture of printed type from the texture of inserted drawings and test a new source.
