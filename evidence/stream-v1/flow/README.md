# When does a line end a sentence?

A printed line can end between words, inside a word or at the end of a paragraph. In 578 test images, the original camera transcribed 9 pages without a single edit. Changing only the treatment of the line separators raised this to **281 pages**. The extra network has 7,811 parameters. The original rectangles remain available even where two lines become one in the proposed reading.

[Run the CPU reader](../../../models/glyph-stream/flow/) · [Open the local desk](http://127.0.0.1:8180/read?example=paper) · [Study design](design.md) · [Results](result.json) · [Recount](recount.json)

[![A character at a Chinese line break, highlighted in the original page and in the proposed reading](browser/page-view.png)](browser/page-view.png)

### Which marks can change?

The camera creates a synthetic position at a line break. A [classifier](../../../radial/stream_flow.py) reads relative line geometry, widths and local character classes. Its three outcomes are a newline, a space and direct continuation. Only a synthetic address can be omitted. Every surviving position maps to one position in the original stream. A mark lacking a reading can retain its own pixels without a Unicode name.

We varied wrapping and print geometry on 53,248 [training texts](material.json) drawn from all 13 pretraining collections. The network learned from 957,910 synthetic boundary examples across 16 epochs. It recovered 46,673 of 48,599 held validation boundaries. These are simulated breaks. The [fit](fit.json) took 32.5 seconds of updates on one CPU core. No assistant weights changed.

### Pages that preserve paragraph boundaries

Development material supplied 289 distinct texts, including 246 with paragraph breaks. Each collection supplied 24 except the early book collection, which supplied one long enough. We required every character to be printable and checked exact text and source-key disjointness from this layout training sample. Each text produced one clean page and one damaged version. The camera received the whole picture. These are newly typeset images of development texts. The experiment cannot establish performance on photographs of arbitrary books or exclude earlier exposure of the language model.

| Treatment | Edits / 247,356 characters | Mean page error | Perfect pages / 578 | Retained paragraph breaks / 2,114 |
| --- | ---: | ---: | ---: | ---: |
| Original camera | 4,675 | 1.912% | 9 | 2,110 |
| Space | 4,661 | 2.033% | 42 | 0 |
| Join | 5,123 | 2.146% | 20 | 0 |
| Learned | 1,140 | 0.476% | 281 | 1,959 |

The learned version improved on the camera by 1.435 percentage points in mean character error (95% paired interval 1.333 to 1.538). It improved on always inserting a space by 1.557 points (1.372 to 1.751) and on always joining by 1.670 points (1.550 to 1.793). We averaged the two versions within each document before the 10,000 paired bootstrap draws. The model lost 151 paragraph boundaries retained by the camera in aggregate. It returned 2,019 newlines in all. It read 142 clean and 139 damaged pages perfectly.

### Questions about continuous print

The [earlier questions](../reading-layer/transfer/) cover 96 English and 76 Chinese articles. Each has two questions. These are repeated materials. The [79.52M language model](../assistant/) reads the article and a typed question, then writes a short answer without supplied alternatives. We count a normalized exact answer only if generation stops naturally. The last two columns count articles with both answers correct for the damaged condition.

| Reading | English clean / 192 | English damaged / 192 | Chinese clean / 152 | Chinese damaged / 152 | English both / 96 | Chinese both / 76 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Typed reference | 92 | 92 | 33 | 33 | 20 | 5 |
| Camera | 68 | 68 | 20 | 20 | 11 | 2 |
| Space | 89 | 91 | 32 | 32 | 19 | 3 |
| Join | 77 | 78 | 31 | 31 | 15 | 4 |
| Learned | 89 | 91 | 35 | 34 | 21 | 5 |

On damaged pages the learned reading raised answer accuracy relative to the original camera by 11.98 percentage points in English (6.25 to 17.71) and 9.21 in Chinese (3.29 to 15.79). With a space at every break, English accuracy was the same. The difference of two Chinese answers against this simple rule has a paired interval of −2.63 to +5.92 percentage points. The case for learning the breaks rests on the document readings, including the recovery of paragraph structure.

The result depends on the visual sensor. Sending the same automatic cuts through the [four-table recognizer](../reading-layer/) and learning only their separators gave 13/192 and 22/152 on damaged pages. It made 29,734 edits across the 578 document images. This sensor does well on separate typeset characters. Tight crops, loose crops and background texture change the input to each letter classifier.

### Reproduction and limits

One [production run](freeze.json) used an RTX 4090 D for the auxiliary recognizer and language assistant. The line camera ran on CPU. It took 589.9 seconds in total, including 473.7 seconds for the document camera and 0.47 seconds for boundary inference on the archived and new pages. There were 5,504 logical questions across all conditions and 3,616 distinct requests. Matching token sequences shared responses. [Independent checks](recount.json) reproduced the 578 images, 243,019 original rectangles, all questions and 66 intervals. The first checker used exact list equality for the floating endpoints. A one-unit rounding discrepancy led us to compare each endpoint to within 10⁻¹⁴. The largest difference over the successful recount was 2.78 × 10⁻¹⁶. No original score or reply changed.

The [print-only package](deployment-print.json) includes 24,467,169 asset bytes with licenses and 226,675 source bytes. On the first clean and damaged page of every collection it reproduced all original glyph streams and proposed readings. The median single-core time was 0.54 s per image plus 0.10 s to export and check both views. These numbers exclude program startup. Three isolated launches took 2.36 to 3.04 s. The [full camera](deployment-studio.json) also matched all 26.

The [full public replay](print-replay.json) then recovered all 578 original streams, all 243,019 boxes, every break decision and every proposed reading. Keeping both views took a median of 0.96 s to read and 0.12 s to export per page on one CPU core. Of 248,922 original positions the model joined across 1,706 synthetic line separators, retaining a map for all 247,216 reading positions. These are agreement counts against the earlier run. Only 281 readings matched the source wording in full.

The [browser checks](browser/result.json) used a bilingual [sample page](browser/page.png), chosen to show the interface. Its text was rendered inside the browser. Only the bitmap went to the reader. Changing a visual vector changed the reading and left the original stream unchanged. Raising the score threshold to one left 101 slots as images. The [phone layout](browser/phone.png) and [English controls](browser/page-view-en.png) expose the same state. A short question about what certain characters lacked elicited the fragment “有些”. The passage selector returned the original marks for “有些字没有编码”. The disagreement shows why reading a page, finding evidence and writing an answer need separate tests.
