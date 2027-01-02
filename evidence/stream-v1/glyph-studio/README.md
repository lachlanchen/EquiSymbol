# Where does the sign belong?

[Photos and visual readings](camera.md) · [Inputs and controls](protocol.md) · [Browser run](trial.json) · [Reader only](camera.json) · [Closed installation](../illustrated-port/)

Which sign marks the north gate? In these examples the answer is a piece of the line with no assigned character code. A detector finds the possible signs in the whole page. The optical reader supplies the writing between them. A learned comparison with the question chooses one occurrence. The saved reply includes the ink at that position. No transcription of the sign is needed.

[![Selecting the north gate in a whole printed line](trial/desktop-en.png)](trial/desktop-en.png)

The two signs are public domain [bronze](https://commons.wikimedia.org/wiki/File:%E6%A8%8A-bronze.svg) and [seal](https://commons.wikimedia.org/wiki/File:%E6%A8%8A-seal.svg) drawings of 樊 from Wikimedia Commons. The sentences and their assignments were written for this check. We supplied a complete line, the script of the surrounding words, and a question. We then repeated with the page and question opened from their glyph streams. The selector saw no date, sign label or correct location.

| Page image | Saved page | North reply | South reply | Positions, starting at 1 |
| --- | --- | --- | --- | --- |
| [English, original](trial/en-0.png) | [Glyphs](trial/en-0-source.eqr) | [Image](trial/en-0-answer-0.png) · [Glyph](trial/en-0-answer-0.eqr) | [Image](trial/en-0-answer-1.png) · [Glyph](trial/en-0-answer-1.eqr) | 31 and 64 |
| [English, swapped](trial/en-1.png) | [Glyphs](trial/en-1-source.eqr) | [Image](trial/en-1-answer-0.png) · [Glyph](trial/en-1-answer-0.eqr) | [Image](trial/en-1-answer-1.png) · [Glyph](trial/en-1-answer-1.eqr) | 31 and 64 |
| [Chinese, original](trial/zh-0.png) | [Glyphs](trial/zh-0-source.eqr) | [Image](trial/zh-0-answer-0.png) · [Glyph](trial/zh-0-answer-0.eqr) | [Image](trial/zh-0-answer-1.png) · [Glyph](trial/zh-0-answer-1.eqr) | 7 and 15 |
| [Chinese, swapped](trial/zh-1.png) | [Glyphs](trial/zh-1-source.eqr) | [Image](trial/zh-1-answer-0.png) · [Glyph](trial/zh-1-answer-0.eqr) | [Image](trial/zh-1-answer-1.png) · [Glyph](trial/zh-1-answer-1.eqr) | 7 and 15 |

All eight selections agreed with the question and reproduced the corresponding crop, including when the two drawings traded places. With ordinary letters instead, both pages gave no selection. One candidate wins by default. Even with two drawings, *north* always comes first in these examples. This test cannot distinguish comprehension from that position cue. See [the larger comparison](../marked-paragraphs/) for real questions and the stronger positional control. Neither study demonstrates that the reader knows the drawings' names or ages.

## Switching tasks

The same projected Qwen3-4B-Instruct-2507 body served the reader and writers. The application chooses separate trained updates by task. Its [Vietnamese answer](trial/desktop-vi.png) was *Huế*. For two typed school problems we compared asking for steps with asking for the number alone.

| Problem | Reference | Steps and result | Number alone |
| --- | ---: | --- | ---: |
| 14 boxes of 8 books, 37 lent | 75 | [14 × 8 = 112, 112 − 37 = 75](trial/work-en.png) | [89](trial/number-en.png) |
| 18 boxes of 12 pencils, 59 sold | 157 | [18 × 12 = 216, 216 − 59 = 157](trial/work-zh.png) | [145](trial/number-zh.png) |

Both formats stopped naturally. The [larger arithmetic study](../written-numbers/) reports errors with both methods. Chromium sent 24 requests across two display widths on the same workstation. No outside requests or browser errors were observed. Compare [desktop](trial/desktop-zh.png) and [phone width](trial/phone-zh.png). These captures show the original development interface with the sample button. The isolated edition omits the sample. The run including load, checks and browser actions took 145.2 seconds on one RTX 4090 D with a 10.19 GiB peak in allocated GPU memory.

## Does the application recover the experiment?

The first checks exposed differences in [reading saved records](reopening.md) and [preparing a typed problem](input-rule.md). After the input correction, 900 typed requests each gave the expected bytes from text, native indices and an opened record, [checked without answer inference](keyboard.json). We kept the failures and compared the predictions at both batch sizes.

| Operation | Requests | Matched when replayed at the same batch size | Same answer between research and single-request schedules |
| --- | ---: | ---: | ---: |
| Spacing reader | 12 | 12 | 11 |
| Drawing choice | 16 | 16 | 16 |
| Steps | 12 | 12 | 10 |
| Number | 12 | 12 | 11 |

Matching all 52 under each original schedule leaves four changes between schedules. The first different decisions occurred at indices 0, 20, 20 and 1, counting from zero. One-at-a-time use can give a different answer. The batch measurements describe those particular runs.
