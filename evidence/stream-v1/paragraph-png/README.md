# A paragraph image you can read twice

[Local reader](../../../tools/ilm-menu) · [Original checks](design.md) · [Format](../../../equisymbol/paragraph_png.py) · [All printed requests](pages.json) · [Browser records](reader/result.json)

An answer that wraps like a paragraph can still be an input to the next question. The reader saves the ink and the order of the marks in one PNG. Open the PNG in a normal viewer to see the answer. Attach the same file as a page or a question to pass those marks to the reader.

![The second notice, saved as a paragraph of the actual reply](reader/desktop/note-2-photo-paragraph.png)

### Local use

Run `tools/ilm-menu --open` from a [configured checkout](../../../docs/reading.md). Type into the fields or attach a picture or EQG packet. Choose **Save paragraph PNG** under a reply, then clear the form and attach that file to another request. Switch to the grid to inspect the individual drawings. For an archive keep the original saved file. Messaging apps and photo editors can erase the layout information. A PNG without the index goes through the ordinary visual reader. An inconsistent index gives an error. For large marks that do not fit the paragraph, save the original EQG.

### What the file carries

The layout keeps each mark at its original size, cropping only opaque white side columns. A private PNG chunk, `eqGP`, stores the format version, a width choice, a count, a checksum and six unsigned 16-bit coordinates per mark. Four numbers select visible pixels. Two restore the removed white margins. Decoding recomposes the sheet, including the background, and checks it against the file. A malformed or damaged sheet can be detected. Anyone can produce a new consistent sheet. The checksum does not identify the author of the picture. No answer string, font, address list or copy of the original image is inside this index.

### Checking the actual outputs

Each of the [small notice reader's](../notice-lessons/) 3,809 printed PolicyQA development replies was laid out twice. The 1,973 distinct replies include the reader's mistakes. Both layouts reproduced all 251,274 marks in order, including eight with no spelling, and every original EQG file. The test ran for 167.7 seconds on a single restricted CPU core. It measures fidelity, without awarding any new answer credit.

| Files for all requests | Total bytes | Index bytes included | Median bytes per file |
|---|---:|---:|---:|
| Original EQG | 3,964,847 | — | — |
| Narrow PNG | 19,366,983 | 3,198,120 | 2,471 |
| Wide PNG | 17,711,421 | 3,198,120 | 2,232 |

The packet is smaller. The advantage of the picture is that a person can read it without a decoder. The [two historical forms of 樊](../reopened-answers/) also survived sample for sample. Their old browser packet used different compression. The 8,711-byte original and 9,018-byte canonical encoding agreed in the header and every symbol factor. The reconstructed packet matched the latter byte for byte.

### Inside the running app

The same foreground application completed 21 calls at 1,410 × 1,040 and 21 more at 390 × 844 under Chromium phone emulation. Each view included seven calls that reopened an indexed PNG. For each we also supplied the corresponding EQG. The recovered input packets, actions, rendered output grids and reply packets agreed. A truncated PNG was rejected. The largest recorded layout time for a reply was 21.2 ms over the 42 readings. Network requests outside the loopback server were blocked by the browser test.

* See the [first](reader/desktop/note-1-photo.png) and [second](reader/desktop/note-2-photo.png) pictured notice questions. The first reply quoted the wrong sentence. The second gave the sentence shown above. Attaching that file as a [new passage](reader/desktop/notice-png.png) sent the original answer cells to the model.
* The [Chinese picture](reader/desktop/zh-print-solar.png) yielded 月球. The new pictured question carried that reply between two other groups of glyphs. On the next page the reader returned [1737](reader/desktop/zh-print-solar-second-png.png). It returned [6371](reader/phone/en-print-lunar-second-png.png) about the Earth. These are the [earlier illustrated examples](../question-desk/), with the new intermediate image format.

The two forms of 樊 and a separate passage with seven unrecognised marks from a private book reopened through the same interface. Neither needed to pass through a Unicode transcription. The browser records include hashes for the private inputs and outputs. All shared screenshots show the public examples.
