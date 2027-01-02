# A cut between strokes

A table cell can cover several printed lines. Its original ink remains useful even after the transcription has split a character incorrectly. In these [development pictures](development.json), long rules or changes in background gave column and row boundaries. The older swimming pool pictures used whitespace. Each reading carried a rectangle for every camera mark and structural glyphs between cells. We compared the stored colour samples with the pixels at each rectangle. On all 28 pages the inferred dimensions agreed with the original page. Every non-space centre lay in the correct cell within the specified tolerance.

We built [149,673 printed reference shapes](forms.json) for 20,975 Han characters from eight locally installed font faces. The first classifier compared one crop at a time. It [changed nothing](adjustment.json). In the first Traditional Chinese address the left edge of the second character was about ten pixels away from the camera boundary. Looking on either side of each cut for a minimum in the ink projection let us compare intact characters. The [gap centres](shifts.json) corrected 16 cells. A second pass checked the edges of wider gaps where a number and a character could be separated by a space. We chose its settings on these pictures. Neither pass moved the stored rectangles. A candidate must have substantial internal strokes, centred correlation at least 0.74 and a lead of at least 0.035 over another character. The [second pass](edges.json) logs the location and interpretation of each change privately.

| Development pages | Cells | First reading | Isolated crops | Gap centres | Including edges |
|---|---:|---:|---:|---:|---:|
| Swimming pools, English | 135 | 134 | 134 | 134 | 134 |
| Swimming pools, Traditional Chinese | 135 | 114 | 114 | 129 | 130 |
| Halls, English | 66 | 66 | 66 | 66 | 66 |
| Halls, Traditional Chinese | 66 | 63 | 63 | 64 | 65 |
| Total | 402 | 377 | 377 | 393 | 395 |

Nineteen changed readings yielded eighteen additional complete cells. One correction in an address still left a misread digit. The same error can recur many times in street names, and headers repeat. The evaluation uses normalized, case-folded text without whitespace, including headers. These development numbers guided design. They measure the text available to a subsequent reader. A correct address and a correct phone number on the same page can still be assigned to the wrong person or office.

## Reading an unrelated collection

The [archive receipt](archives.json) identifies the [original WikiSQL](https://github.com/salesforce/WikiSQL/tree/cffb423077756d04c1bac5bcd45167c86903fbcb) training and development streams. The initial download stopped on an incorrectly escaped zero byte in the Git object header check. After correcting the check, the 26,164,664-byte archive matched the publisher's Git blob. Only the four registered streams were extracted. The [selection](selection.json) admitted 12,830 original training questions on 5,736 tables and 1,918 development questions on 837 tables. The [64 pictures](screens.json) use the first distinct tables in the registered ordering. Chromium displayed each original table in a grid. This tests the same model on different questions and values, with cleaner typography than a scan.
