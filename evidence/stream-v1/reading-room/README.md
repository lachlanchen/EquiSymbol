# Inspect a page and ask about it later

Use `equisymbol --start transcribe` on the training workstation. Or open **EquiSymbol Visual Reader** and choose **Read only**. Attach a horizontal page of print. The two views let you inspect what the camera cut and what it thought each shape meant. You can save individual streams in EQG or keep the two layers together in EQR.

![The English page and the proposed reading in the local application](reader/desktop/en-picture.png)

## Use one reading twice

1. Open the [image](reader/desktop/en-picture-page.png) and select **Read into glyphs**. Select a mark and check its location. A repeated pattern has a button to visit the next match.
2. Download **Both views · EQR**. You can also use the [saved pair](reader/desktop/en-picture.eqr). The two sheets contain aligned crops. Keep the original file to preserve the page layout.
3. Clear the page, choose the main reader and drop the EQR into the passage box. Ask *What passes between the Sun and Earth during a solar eclipse?*
4. Compare the reply with the [answer from the reading](reader/desktop/en-both-answer.png) and the [observed evidence](reader/desktop/en-both.png). Download the [actual glyph stream](reader/desktop/en-both-answer.eqg) for use in another question.

用[中文图](reader/desktop/zh-picture-page.png)试读，也可以打开这次保存的[双层字形](reader/desktop/zh-picture.eqr)。选择主阅读器，问「日食发生时，哪个天体运行到太阳和地球之间？」再把[实际回答](reader/desktop/zh-both-answer.png)和[原始图样](reader/desktop/zh-both.png)逐字比较。

Both the uncut pictures and their saved EQR files gave *the Moon* in English and *月球* in Chinese. Feeding just the proposed glyphs back as a passage gave the same replies. The EQR saved the evidence as well. [See the phone view](reader/phone/zh-both.png).

## What the reader retained

Each screen reading has two ordered streams. The first stores actual observed cells, including camera boundaries. The second carries the proposed marks in the same order. When a later request supplies EQR, the default reader computes its answer from this second stream and gathers matching evidence from the first. The saved crops appear on a new contact sheet. An uncut page submitted with the question can take a different path. All three calls are recorded separately.

Two marks share a local address if their trimmed pixel arrays agree exactly, including size, color and opacity. White cells have no such address. The [highlight](reader/desktop/same-shape.png) steps through the 2 appearances of the first English pattern across both views. A separate query found no other identical shape. No spelling can create or suppress a match. Exact identity alone cannot recognize different renderings of a letter.

The [two historical drawings](reader/desktop/drawings-answer.png) from an [earlier reading of 樊](../reopened-answers/) have no code in the current alphabet. Reopening [their packet](reader/desktop/drawings-answer.eqg) preserves both cells and produces no transcription. These shapes arrived with their boundaries.

## Checks on the live applications

| Picture | Printed marks | Returned marks | Edits | Unidentified outputs |
| --- | ---: | ---: | ---: | ---: |
| English | 154 | 154 | 0 | 0 |
| Chinese | 44 | 44 | 0 | 0 |
| Chinese in Long Cang | 124 | 108 | 35 | 0 |

An edit inserts, deletes or replaces a whole cell relative to the canonical input sequence. Literal spaces count. Identical renderings can occur in consecutive positions. The counts of changed cells in the interface compare the observed crop with the proposed glyph. They include harmless redrawings in the regular typeface.

The [calligraphic picture](reader/desktop/brush-page.png) is a paragraph from the [Chinese introduction](../../../i18n/README.zh-Hans.md). The [reading](reader/desktop/brush.png) contains 35 edits. In a separate pass over the original picture the [Chinese question reader](../local-glance/) still found *七点* and *中文*. Its second question referred to the earlier exchange. The [two-page example](../two-readings/books.json) passed the 15 glyphs of [Charles Dickens](../two-readings/reader/desktop/type0/first.eqg) into the next question and selected [1812](../two-readings/reader/desktop/type0/second.eqg) on the second page. The packet hashes match the original demonstration.

Both desktop and narrow touch emulation used the foreground reader on this workstation. Each made 14 readings without a question, followed by separate tests with questions, in both interface languages. Typed input, native IDs, EQG and exported PNG answers recovered their expected cells. Each EQR reproduced both original layers with no camera call. Every returned cell was compared with its saved rectangle. Six separate terminal runs reproduced the observed and proposed streams, including both historical signs, as did a separate in-process reader. Peak server memory in the shared session was 1654.0 MiB in its cgroup with zero swap. The browser ran separately.

The examples were chosen in advance from the [eclipse exercise](../question-desk/eclipses.json), the Chinese introduction, the historical pair and the book exercise. These editorial examples test whether the application transports a reading intact. Accuracy on unseen questions requires [separate measurements](../).

[Design](protocol.md) · [Terminal and Python](../../../docs/glyphs-cli.md#turn-a-picture-into-a-reusable-glyph-stream) · [Desktop and phone](reader/result.json) · [Six exports](export.json) · [Browser checks](../../../research/reading_room/browser.py) · [Independent unpacking](../../../research/reading_room/export.py)
