# A visual answer can have many correct addresses

[Question](plan.md) · [Training record](training.json) · [Training edition](../glyph-dialogue/training.json) · [Restoration](../../../research/glyph_composition/source.py)

We restored **129,440** pictured requests and their replies. The segmentation of the reply comes from the [original training program](../page-encoder/writing/actions.md). Each step asks the writer to produce a visible sequence of marks or finish. The problem is to assign probability to what the reader will see.

| Group | Requests | Source marks | Reply marks | Steps including stop | Matching source intervals |
| --- | ---: | ---: | ---: | ---: | ---: |
| pair | 26,160 | 23,875,874 | 3,484,248 | 445,260 | 7,999,526 |
| single | 17,700 | 8,999,354 | 211,409 | 61,969 | 56,145 |
| series | 13,755 | 8,903,364 | 1,637,480 | 247,286 | 4,057,631 |
| field | 22,366 | 7,244,657 | 1,239,897 | 132,352 | 890,387 |
| formation | 3,519 | 1,015,023 | 261,079 | 42,166 | 287,703 |
| hand | 16,384 | 1,018,056 | 16,384 | 32,768 | 16,384 |
| stages | 9,076 | 644,865 | 108,875 | 21,720 | 12,644 |
| span | 12,288 | 7,745,091 | 114,209 | 24,576 | 12,288 |
| lexical | 8,192 | 520,591 | 53,640 | 19,234 | 11,704 |
| Total | 129,440 | 59,966,875 | 7,127,221 | 1,027,331 | 13,344,412 |

The material includes English roots, affixes, formation and word histories, Mandarin readings, Chinese definitions, historical forms and requests to find pictures without a character code. The original record gives the contribution of dictionary sources including Ayto, Jin, Hanziyuan, Duan, Shuowen and the graph-backed entries. Several sources can contribute to one article. The requests follow constructed question forms and include examples of transporting an image.

Of 596,250 single-mark steps, 446,472 could use more than one source position. In 48,913 of 301,641 longer steps, the entire strip occurs more than once. Matching includes overlaps. The longest strip spans 690 pictures. The maximum number of matches for a single action is 253.

Only **34,826** steps asked for a shape absent from the entire input. Three pictures suffice to supply them. They are the printed forms of “A”, “O” and “—” in this edition. In 15,417 further steps one of these literal forms also occurs on the input page. Such a small palette is possible because this is a quotation task. It cannot supply a general translation vocabulary. The model must learn what to take, in which order, and when to stop.

## Checks on the underlying pictures

The restored edition contains 23,814 printed pictures at 32 by 32 pixels and 55,829 saved training images at 48 by 48 pixels. Distinct rectangles gave distinct frozen 384-coordinate camera observations in this sample. The training images retain the historical normalization. A higher resolution source may contain distinctions that the normalized archive no longer records. At inference a selected interval must return its original rectangles, regardless of the resolution used for attention.

The preparation checks the source and complete response of every row against an independent whole-field decoding of the earlier archive, stripping only the structural wrapper. It recovers 416,512 ambiguous positions among the 483,307 draw actions eligible for copying in the [earlier comparison](../page-encoder/writing/library/singles/). The transient input index groups by exact pixel identity. That index never enters the model as a lexical feature. The private training arrays occupy 350,376,928 bytes. Rebuilding them on one CPU core took 19.37 seconds, using 967.0 MiB peak memory and no swap.
