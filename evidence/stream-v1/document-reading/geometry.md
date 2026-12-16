# What a page reader must recover

[Study](protocol.md) · [Source correction](word-geometry.md) · [Training statistics](geometry.json) · [Recount](../../../research/document_reading/geometry.py)

The training list contains 39,463 questions on 10,194 scans. The transcription archive contains a matching annotation for each training page. The 1,824,105 word annotations have 9,828,869 characters, all printable ASCII. Of these word boxes 22 have zero extent on one axis. No box crosses an image boundary.

| Measurement in the training transcripts | 5th percentile | Median | 75th | 95th |
| --- | ---: | ---: | ---: | ---: |
| Words in a scan | 32 | 146 | 232 | 447 |
| Characters with one space between words | 233 | 926 | 1,484 | 2,819 |
| Height of a word envelope in original pixels | 21 | 31 | 34 | 44 |
| Height with the longer page edge at 1,024 pixels | 9 | 14 | 16 | 21 |

Reading only the first 960 glyphs risks missing much of a document. Even the median length leaves little room for a question. At the other extreme, reducing the longer edge to 1,024 pixels leaves one in twenty word boxes nine pixels high or less. These two measurements motivate a coarse view of the page for locating text and a second look at the **original** ink for reading. They also motivate a common comparison of answers across a whole scan.

In 30,128 questions at least one complete training answer occurs literally in the source transcript (words separated by spaces), rising to 33,062 after lowercasing both sides and 35,748 after also removing whitespace. These counts establish the incidence of a string. A repeated name may occur in a different field. Recognition can both erase and introduce possible matches. No accuracy on original scans follows from this calculation.

Only the training list and its matching OCR members contributed to the census. The first training shards were used in the separate format check. Agreement of page identities and full image geometry with all twelve high-resolution training files still needs a separate check before fitting.
