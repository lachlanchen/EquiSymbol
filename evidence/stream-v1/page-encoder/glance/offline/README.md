# A visual reader that runs inside a saved page

[Open the visual reader](https://lachlan.lazying.art/EquiSymbol/reader.html?lang=en) · [中文版](https://lachlan.lazying.art/EquiSymbol/reader.html) · [Download the complete file](https://github.com/lachlanchen/EquiSymbol/raw/refs/heads/main/docs/reader.html) · [Test protocol](protocol.md)

Open the file in a current desktop browser with WebAssembly SIMD. Type a question, paste the material you want to ask about and press **Read**. The network points to a continuous strip on the page. Press a cell to move it, draw in it or change it to a picture. **Save passage sheet** exports a PNG that preserves the rectangles and their order. Reloading the sheet reproduces the ink without any spellings. The [native reader](../../../../../radial/quote_glance_cpu.py) also accepts this format.

[![The reader selects Tom in the original English passage](en.png)](https://lachlan.lazying.art/EquiSymbol/reader.html?lang=en)

## Where the reading breaks

The [shifted reader](../README.md) has 381,666 trained parameters. It sees 16 × 16 thumbnails, visual repetitions and position features. The same two attention blocks run three times with displaced group boundaries. It returns at most 96 consecutive cells from a question and passage of up to 960 cells combined. The network always chooses an interval, even for unanswerable questions. The displayed score is the probability it assigns to that interval. The [two balanced codes](../../../../../radial/stream_edges.py) protect the position and length after selection. A wrong choice survives that protection too.

* In an authored album story, exchanging Tom and Lee changed the selected answer from Tom to Lee. In [the Chinese version](zh.png) it gave only the common first character 小 in both orders. That misses the distinction between 小周 and 小李.
* [Replacing the T with a drawing](draw.png) changed the answer to Back. Reloading the edited page without labels preserved this error. A single unlabelled mark with transparency made a lossless return trip. With only one possible location this checks transport alone.
* The typed astronomy example gave Moon. On [a two-line printed picture](photo.png), the recovered strip extended through “orbits the Earth”. Gaps and stroke profiles provide approximate line and cell boundaries. The browser uses a geometric splitter for ordinary high-contrast print. Its cuts can be wrong, particularly for handwriting, vertical columns, joined scripts and complex layouts. Cells wider or taller than 128 pixels are reduced during photo capture. For exact work use the framed PNG.
* Text uses browser fonts and grapheme boundaries. EquiSymbol IDs and external UTF-8 byte pieces are decoded before drawing. The model receives the rendered pictures. For a span of unchanged named cells, the reader takes the corresponding text from the source and encodes it again. Any unnamed cell suppresses the text projection. [Inspect the actual fields and address](code.png).

These are development examples. For the measured language limitations and comparison with the 40.57-million-parameter model, see the [question study](../README.md).

## How much precision survives a smaller file?

The [registered comparison](protocol.md) replayed the same 5,631 requests used in the [CPU test](../native.md). These include repeated interventions on the same pages, so the pooled totals below measure implementation agreement. They are not an estimate from 5,631 independent questions. Each implementation received the original physical thumbnails and equality relationships. This tests the browser network after input capture. Font or camera changes can alter its inputs.

| Stored weights | Weight bytes | HTML bytes | Addresses retained | Certified unchanged | Exact hits | Median network ms |
|---|---:|---:|---:|---:|---:|---:|
| [Single](f32.json) |1,562,688|2,358,431|5,631|5,631|645|8.86|
| [Half](f16.json) |781,344|1,316,638|5,621|5,503|644|8.46|
| [Signed byte matrices](i8.json) |432,320|851,525|5,400|2,812|644|8.49|

The signed-byte payload includes 2,864 single-precision row scales occupying 11,456 bytes. All three formats expand into the same 1,562,688-byte buffer. Each runs one WebAssembly SIMD kernel under Node 18.19.1. Times refer to scoring prepared observations, excluding printing, file decompression and the user interface. Packing the weights changes storage. It does not reduce the number of operations in this kernel.

A change of precision can alter the answer without changing the grade. Of 231 changed positions with byte matrices, 210 retained the grade, 11 lost credit and 10 gained credit. Half precision lost one and gained none. Every changed position also changed the returned image.

| Earlier panel | Requests | Single exact | Half exact (moved) | Byte exact (moved) |
|---|---:|---:|---:|---:|
| Primary |3,078|458|457 (6)|460 (127)|
| New |903|123|123 (1)|122 (42)|
| Additional |530|23|23 (1)|22 (26)|
| Transfer |1,120|41|41 (2)|40 (36)|

For each replay let $g$ be the top reference score minus the runner-up and let $e_i$ be the change in score at valid interval $i$. If $g>\max e_i-\min e_i$, the winning interval is unchanged because its lead over any rival falls by at most this range. The [comparison](../../../../../research/check_pocket.py) bounded both sides outwards for all 192,382,981 valid scores per format. The [independent recount](recount.json) verified all addresses, pixel hashes, transitions and margin tests against the individual ledgers for [single](f32.jsonl.gz), [half](f16.jsonl.gz) and [byte](i8.jsonl.gz) storage. This is a retrospective check for the supplied inputs. The public page keeps full precision.

## Standalone deployment

The [HTML source](../../../../../docs/reader.html) is 2,358,431 bytes, including a 45,317-byte program, 1,562,688 bytes of packed parameters and rotations, and a 98,493-byte reversible token table before base64 encoding. The network uses 8 MiB of fixed WebAssembly memory. Browser memory, source pictures and the interface are extra. The [builder](../../../../../radial/build_pocket.py) adapts the pinned CPU recurrence to two 128-bit vectors, with a range-reduced exponential and [Abramowitz and Stegun, eq. 7.1.26](https://legacy.convertit.com/Go/InfoElSalvador/Reference/AMS55.ASP?Page=299&Res=150) for the error function. There are no imported math libraries, remote fonts or inference requests. The page contains no benchmark answers.

On Chromium 158 with networking disabled, opening the local file through its first Chinese result took 372 ms in an existing browser. Redisplaying the English question with warm font caches took a median of 27.2 ms over twelve clicks, through the synchronous DOM update. These are single-workstation observations. Browser painting, starting the browser and transferring the file are outside the latter clock. [Narrow display](narrow.png) · [19 interaction records and six screenshots](browser.json) · [Browser check](../../../../../research/check_pocket_browser.py)

The browser test read back both sides of the 288-byte address and checked the selected image, sheet, individual cell positions and any returned text encoding independently in Python. All 19 exports matched their selected source rectangles. It admitted a 960-cell request, rejected a longer input and rejected a reserved token ID. Network monitoring recorded the local document and four local image blobs. The browser check uses a temporary profile and captures downloads in memory. It does not measure web server availability.

To rebuild on the training checkout with the [authenticated terminal state](../find-shift.json), use Clang with SIMD support and either wasm-ld or the Rust toolchain's rust-lld. To run the reader anywhere else, open the single HTML file directly.

```sh
python -m radial.build_pocket reader.html
python -m pytest -q tests/test_pocket.py
```

The [tests](../../../../../tests/test_pocket.py) use generated weights, synthetic shapes and the native token table. They check the float and integer unpackers against independent arrays, execution at the capacity boundary and preservation of invisible RGB channels. Hardware, browser fonts and differences in arithmetic can affect individual readings.
