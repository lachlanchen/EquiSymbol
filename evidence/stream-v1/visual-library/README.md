# Reading a dictionary in its original shapes

A reader can quote a bronze inscription without knowing a character code for it. After reading the question as an image, this model writes a headword and opens that entry in a local book. It sees a numbered picture of the page and the question. Each numbered region temporarily becomes one possible output mark. It writes the selected ink, recovers its address from the ink and then makes the next choice, including when to stop. The reference book supplies the quotation. The model must decide which entry, which parts and in what order.

[Use the reader](interface.md) · [Sources](../shelf/) · [Protocol](protocol.md) · [Training](method.md) · [Actions and margins](alphabet.md) · [Complete scores](result.json)

## Did it answer both questions?

On each of 224 held families we asked two different questions in English and the same two in Chinese. A character question asks for two historical forms in a specified order, followed by the Mandarin reading. Its partner reverses the two forms. A word question asks for one field. Its partner asks for another. Success requires the correct entry, exact returned shapes in order and a natural stop on both questions for that language. The two languages are averaged within each family. Intervals resample families 10,000 times.

| Source | Original model | With book training | Change in percentage points (95% interval) | Correct page given | Renumbered | Row labels hidden |
|---|---:|---:|---:|---:|---:|---:|
| Chinese character | 0/256 | 134/256 | +52.3 (44.5 to 60.2) | 238/256 | 234/256 | 0/256 |
| English word | 0/192 | 162/192 | +84.4 (78.6 to 89.6) | 175/192 | 176/192 | 40/192 |

The three right columns use the trained reader and supply the correct page. The family-level improvement and both page-reading criteria passed. The originals and both conditions share the [Qwen3-VL-2B-Instruct backbone](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) and the physical output mechanism. The experiment compares learning to use the book on that backbone. It cannot measure the contribution of pretraining or exclude earlier exposure to these sources.

## Where the reader loses an answer

| Individual request | Original title | Trained title | Original full answer | Trained full answer | Trained, given the page |
|---|---:|---:|---:|---:|---:|
| Chinese character | 96/512 | 318/512 | 0/512 | 305/512 | 492/512 |
| English word | 253/384 | 361/384 | 10/384 | 345/384 | 367/384 |

Of 207 missed character answers, 194 failed at the title. The other 13 opened the right page. On 168 of the 194 title errors the catalogue did open a page, but for another character. Checking only that a page opened would overstate accuracy. For words, 23 of 39 misses began at lookup. Among questions about characters, the two language versions yielded 67/128 complete pairs each. Among questions about English words the English requests yielded 86/96 pairs and the Chinese requests 76/96.

| English evidence | Right entries /64 | Full answers /64 | Complete pairs /32 |
|---|---:|---:|---:|
| Book entry | 64 | 62 | 30 |
| Affix | 60 | 59 | 29 |
| Borrowing | 61 | 58 | 27 |
| Composition | 63 | 57 | 25 |
| Word history | 58 | 56 | 27 |
| Root | 55 | 53 | 24 |

Moving the first row to the end required new numbers. The reader preserved the nonempty ink and stop while changing numbers on 480/512 character and 372/384 word requests. Some unchanged answers were wrong. The [margin calculation](transfer.json) certified 364 character and 352 word transfers, including three incorrect word replies. With the correct original page, 996 of 1,024 requested historical drawings appeared in their correct positions. The corresponding end-to-end count was 617.

## What was trained and measured

The private library used here has 484,756 entries. The [training set](requests.json) draws on 2,048 character and 2,048 word entries. All 16,384 training requests and 1,024 updates went into one additional 6,225,920-value update on a frozen 2,127,532,032-value model. [Training](fit.json) took 838.4 seconds on one RTX 4090 D. Peak allocated GPU memory was 7.67 GiB and the whole-board counter changed by 241 kJ over the measurement window. The [original](untouched.json) and [adapted](adapted.json) runs took 144.3 and 127.2 seconds for their 896 end-to-end questions in groups of four, including preparation of the question, reading, catalogue access and writing. Including all supplied pages, archive handling and startup, their processes took 462 and 404 seconds. Neither measurement is single-query latency.

All streams passed [physical replay](freeze.json) before scoring. A separate [browser check](../visual-dialogue/desk/books.json) used four known examples in two languages. Each opened a page, and every one of the eight returned marks agreed with the addressed row. One follow-up about the displayed page reached a stop. These are interface checks. The book contents, downloads, screenshots and example wordings stay local.

The historical forms reproduce a particular collection. Their interpretation, chronological placement and the correctness of an independently generated explanation are separate questions. The [illustrated writer study](../illustrated-guide/protocol.md) asks the reader to attach its own words to the marks.
