# Can one reader choose the right kind of answer?

A classifier that reads only the question recovered 22 English ordering pairs and 12 dictionary pairs. It lost nine English and ten Chinese pairs after the history questions were rephrased. Both losses exceed the [two percentage point allowance](design.md). The local studio keeps its existing default.

## Routing from the pictures of words

The [classifier](../../../../radial/stream_dispatch.py) uses short runs of exact glyph images in a question. It selects one of three small editors that share a language model, an optical reader, a spelling table and a local library. One editor learned to order drawings, a second to quote a field, and a third to [give the requested quotation before the illustrations](../position/). The selected editor writes the search term and the reply. An incorrect page or an incomplete answer counts against that editor. There is no retry.

We divided 197,626 training questions by family, fitting the classifier on 177,919 and withholding 19,707. No question image received two different training labels. On withheld families the classifier predicted the original lesson on 19,704 questions. Always choosing the most common lesson gave 8,778. The [fit](fit.json) reached the prescribed 80 iterations and took 76 seconds including data preparation on one CPU. Rounding the coefficients to single precision changed no decisions. This test measures recognition of familiar exercises. The new wording below exposes a separate problem.

## Complete replies

Each row counts whole entries. Both questions about an entry must pass. For illustrated history this includes the name, pronunciation, distinct requested quotations, the original drawings in order and a natural stop. The first four rows and the last use the model's own lookup. Ordering uses the supplied entry. The baseline always uses the quotation-first editor. Intervals resample entries in pairs and measure the change in percentage points.

| Test | Entries | Quotation first | Automatic choice | Change and 95% interval |
|---|---:|---:|---:|---:|
| Earlier English | 320 | 249 | 245 | −1.25 [−2.50, −0.31] |
| Earlier Chinese | 320 | 272 | 263 | −2.81 [−4.69, −1.25] |
| Reworded English | 320 | 285 | 276 | −2.81 [−4.69, −1.25] |
| Reworded Chinese | 320 | 253 | 243 | −3.12 [−5.31, −1.25] |
| English ordering | 256 | 226 | 248 | +8.59 [4.30, 12.89] |
| Chinese ordering | 256 | 198 | 199 | +0.39 [−2.34, 3.13] |
| Dictionary test | 64 | 43 | 55 | +18.75 [9.38, 29.69] |

Forty of the 1,280 reworded history questions went to the field editor. Giving the correct page still left losses of nine and ten pairs respectively against the same control with the page supplied. A better title alone cannot recover these losses. A different entry substituted under the same conditions produced zero complete history pairs in either language. The [scores](result.json) include ordinary questions, both dictionary sets, swapped picture order and all paired intervals. These are repeated engineering comparisons on known books and questions. They cannot estimate performance on a new library.

## Cost and checks

The [shared model](../../../../radial/stream_shared_editor.py) has 79,524,480 language parameters and 264,864 optical parameters. The decision uses 49,155 coefficients. Each editor adds 1,357,698. All three together with the shared parts occupy 83,911,593 parameters, of which 81,196,197 participate in one path. A 41,943,040-byte shared table, library and input cameras have separate costs. The [generation run](freeze.json) took 1,309 seconds on one RTX 4090 D, peaking at 2.03 GB allocated and 15.45 GB reserved by the GPU allocator. It recorded 4,608 question decisions and 15,616 replies across page conditions. The [recount](verification.json) checks the selection, original ink, scores and intervals independently. Two dictionary test replies exceeded the earlier short budget and were scored under that limit.
