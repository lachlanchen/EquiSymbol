# Ask a page

[Page session](../) · [Live browser checks](report.json) · [Implementation](../../../../radial/stream_folio_desk.py) · [Reader and writer](../../visual-language/)

A printed question can have a visual answer even when the model cannot spell it. The crop returned for the second question below reads 杭州. The camera retains both original signs. Only 州 has a usable spelling in the selected stream. The square on the right marks a gap. It does not replace the first picture in the file.

[![Three questions about the same page. Compare the returned 杭州 with the spelling on the right.](river.png)](river.png)

## Try the reader locally

Use the full source checkout with the [Studio assets and visual release](../../../../docs/visual-reader.md). Set the two visual model environment variables as in the installation guide. Start the server with the same options and the page module.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    CUDA_VISIBLE_DEVICES= python -m radial.stream_folio_desk --port 8180
```

On that machine, open the [Chinese postcard](http://127.0.0.1:8180/folio?lang=zh&sample=river&run=1), [travel note](http://127.0.0.1:8180/folio?lang=en&sample=letter&run=1) or [printed line](http://127.0.0.1:8180/folio?lang=en&sample=coat&run=1). Each link requests a fresh model response. The links require the local service. A plain source checkout lacks the trained weights. The tests used the installed 20,732,233-parameter CPU release. The local camera reads each image once per request. Each question has its own passage selection. No answer from an earlier question goes into the next one.

* Upload a page or print a note in the browser. For either mode the service receives an image with no page transcript. Other options include direct text, token IDs and exported streams. Enter up to eight questions, one per line. Each question together with the source must fit within 960 glyphs.
* Select a question to see its evidence. The percentage is the probability assigned to that interval among the alternatives under the model. The reader always chooses a passage, even for an unanswerable question.
* Select a cut or a cell to change the reader's working view. Type a single sign or supply an image. A change is bound to the original stream fingerprint. The observed evidence stays intact. The browser sends the current edits with each new reading.
* Open the two streams under any answer. Save either stream as a lossless HTML sheet, or use it directly as a new page. The visual writer remains available at [/visual](http://127.0.0.1:8180/visual).

## What the live model did

The [travel note](letter.png) produced “station cafe” for the location. Its answer for the object included the location too. Across a line break the spelling joined “lost” and “property”. The typed page and the same content as native token IDs produced identical working streams and answer pictures. The [coat](coat.png) shows a more serious failure. Asked for the color, the reader chose “baker” with 98.1% of its selection mass. The color on the page is red.

The [browser test](../../../../research/page_session/browser.py) exercised 10 requests with 26 answers. Every observed output matched its original interval, and every selected output matched its working interval. The check verified every image crop, replaced a mark with an unencoded picture, restored it, and reused an exported answer. It also checked [picture-only output on mobile](mobile.png) and the earlier interface files. These are fixed public examples for checking the interface. They cannot estimate accuracy on new documents.
