# Reading a digital book with its original drawings

Drop an EPUB into the [workbench](../../desk/README.md). The first illustrated paragraph opens automatically. Move between passages, search, or turn off **With drawings** to include plain text. The server reads the local file for each request and sends only the chosen paragraph to the model. Clearing it removes the book from the active view. In the browser, use EPUBs up to 13.5 MB. No external website is needed.

Each printed sign has a position in the sequence. Repeated pictures at different positions can share one local address. In the first illustrated paragraph of 《甲骨文小字典》, the same 32-bit RGBA bitmap occurs at positions 48 and 166. A browser download contains 184 cells, two references and one picture. All 86 occurrences of 60 distinct pictures across the 71 illustrated paragraphs of this volume passed an [additional native check](desktop.json). Four browser downloads matched the fresh model input byte for byte. The book and its screenshots remain private.

## What was measured

An EPUB spine or HTML paragraph supplies image positions to this reader. It has no access to the earlier image detector's predictions. The [camera](../README.md) receives a flattened image and has to estimate those boundaries. A source round trip measures preservation. It cannot establish that the model inferred a boundary, understood an old sign or answered a question correctly.

| Earlier source selection | Blocks | With drawings | Picture occurrences | Text positions |
| --- | ---: | ---: | ---: | ---: |
| Chinese dictionary, development and test | 120 | 60 | 74 | 10,446 |
| [First six English works](../print/sources.json) | 40 | 20 | 59 | 41,051 |
| [Second six](../contrast/sources.json) | 44 | 22 | 68 | 45,372 |
| [Further seven](../regions/material.md) | 162 | 81 | 147 | 92,000 |
| Total | 366 | 183 | 348 | 188,869 |

The [replay](result.json) passed all 366 blocks in both vocabularies. It compared the text, object positions, source digests, RGBA values, all addresses and the decoded framed PNGs. There were 288 distinct rasters and 325 within-block picture addresses. All primary inline images count here, including larger illustrations omitted from the small-drawing recognition tasks. The earlier inventories contain 652 additional layout records of these blocks. The first verification stopped because it compared destination rectangles across different layouts. The [corrected code](../../../../research/check_stream_publication.py) compares all source fields and ignores only the destination rectangle for this deduplication.

| Format | Addresses | Total bytes |
| --- | ---: | ---: |
| Native visual file | 59,924 | 5,096,097 |
| Partner visual file | 52,142 | 7,935,137 |
| Framed PNGs | — | 19,008,988 |

This verification took 68.3 seconds on one CPU core with 545 MB peak memory and zero swap. Language weights do not enter the comparison. The original index counted 35,032 headings and paragraphs, including 595 with pictures and one over the block limit. Of these, 34,666 are outside the paired check. The collections include private copies of the user-supplied dictionary and the identified Project Gutenberg HTML editions. Only the resources supplied with the local files can be opened. Indexing a reference in an HTML file does not imply that the image is present on disk.

## Python

```python
from pathlib import Path
from radial.stream_publication import Book
from radial.stream_exchange import dumps

# agent is a loaded radial.stream_unified.Model.
book = Book.epub(Path("book.epub").read_bytes())
index = next(i for i, e in enumerate(book.entries) if e.sources)
line = book.at(index, agent.joint.alphabet.spelling.tiles)
wire = line.tape(agent.joint)
Path("line.eqg").write_bytes(dumps(wire))
question = agent.see(wire, "What is shown here?")
```

`Book.html(raw, resources)` takes document bytes and a map of relative names to bytes. The [reader](../../../../radial/stream_publication.py) covers heading and paragraph content, folds runs of whitespace, ignores comments, scripts and image attributes such as alternative text, and does not interpret CSS. An unsupported image, a missing resource or an unreadable block triggers an error. The high-resolution download is the reference for display. A text-only model receives a placeholder at an unencoded position. The visual writer needs the corresponding picture bank.

[Prospective scope](plan.md) · [Browser check](../../../../research/check_stream_book_browser.py) · [Core tests](../../../../tests/test_stream_publication.py)
