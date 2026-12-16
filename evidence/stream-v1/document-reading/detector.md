# Locating print on the original scans

A [16,205-parameter network](../../../equisymbol/scan_vision.py) now predicts likely word centers and four side distances. It sees the whole page scaled to fit 1,024 × 1,024 pixels. The downstream reader can return to each proposed area at its original resolution. The network gets no word identities.

[Projection](projection.json) covers all 10,194 pages and 39,463 questions in the DocVQA training release. Five unusually large scans required a [larger input allowance](page-size.md). The test split was never loaded.

| Training-release subset | Documents | Pages | Distinct rasters | Usable rectangles | Word strips for CTC |
|---|---:|---:|---:|---:|---:|
| Fitting | 5,016 | 9,675 | 9,670 | 1,728,405 | 1,721,334 |
| Development within training | 256 | 519 | 519 | 95,678 | 95,271 |

The groups share no page raster. Twenty-two degenerate rectangles have no usable area. The word reader also sets aside strips outside the length and alphabet conditions. The [selection of the training budget](locate.trial.json) used 128 timed updates with a discarded state. The [final detector](locate.json) started from the original initialization and completed all 41,280 updates, eight passes in sampled area, on one RTX 4090 D. The update loop took 197.51 seconds and the recorded run took 213.13 seconds. Peak device allocation was 12,649,693,696 bytes. A separate CPU restore verified the model and the terminal tensor digest.

Mean training loss fell from 0.9191 in the first pass to 0.5625 in the last. These scores concern training patches. Detection on complete pages, word reading and answering a question require separate measurements under the [optical comparison](alignment.md) and [validation design](validation.md). Original documents, optical targets, derived weights and individual responses stay private to the research setting.
