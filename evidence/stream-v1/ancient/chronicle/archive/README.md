# A six-period local edition

[Public atlas](../reader/) · [Design](plan.md) · [Source counts](index.json) · [Offline check](release.json)

This edition preserves **21,943 original glyph images** on 12,328 pages from the [illustrated archive](../../../illustrated/). It keeps 16,673 EVOBC, 488 OBIMD and 4,782 Hanziyuan pictures. The source classes distinguish oracle bone, bronze, Spring and Autumn, Warring States, seal and clerical forms. Just 343 pages have an example for all six. A blank field records an absence in this collection. It carries no claim about the existence of a historical form.

The layout retains 12,309 printed titles, 858 additional printed variants and 19 titles without local print support. A printed alias must have a unique traditional destination and distinguishable ink. The titles link to 10,393 Mandarin readings and 8,131 English definitions in [Unihan](https://www.unicode.org/Public/17.0.0/ucd/Unihan.zip). The glyph images and page addresses remain local. No private source file is required for the separate [Commons edition](../).

## What changed with scale

The [optical index](descriptors.json) holds 35,110 directions at 128 signed bytes each, 4,494,080 bytes in total. On one CPU core encoding took 47.06 s. With each query picture removed from its own search, full and reduced precision agreed on the first suggestion for the first 64 original images and on the set of five for 57. They both identified the correct page just **once** at rank one and three times within five. This small compression check illustrates how hard it is to match a different witness. The interface keeps the suggestions separate from exact digital identification.

The [image check](type_plates.json) verified every original and refused 21,943 one-pixel changes. The [print check](../reader/type_release.json) reproduced all 25,414 cells in the 192 earlier questions. The offline edition and native reader agreed on all 128 two-turn and 64 single-sentence presentations, including selected cells, available drawings and stop. Eight interactive exports agreed on the returned pixels and both native and browser address bytes. Tests included an independent anonymous HTML sheet and a picture from each collection. These checks reuse the existing questions and do not measure general reading.

The local file contains 42,432,524 bytes. Its SHA-256 is `a1f8342589c7edd3355b0f9ce95c6b04524e5471f3dc4477d09fff41ca654cf1`. Where the original inputs are installed, the command `python -m radial.trace_forms --private --text '馬' --out horse` writes a glyph sheet, framed PNG, binary address and a record of its sources.
