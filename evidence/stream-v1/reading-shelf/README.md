# Finding a printed page from a typed question

A typed question gives a search engine two different views. One is the page of marks the question would make on paper. The other is the wording already available at the keyboard. Combining the two rankings selected **497/512** intended Web photographs. In nine books the same rule selected the designated page and gave an exact answer on **32/72** questions. A question supplied only as an image cannot use this extra text channel.

## What each reader saw

The [visual directory](../reading-library/) retained up to five optical readings of each detected site. A separate [Qwen3-VL-Embedding-2B checkpoint](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/tree/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda) produced one normalized 2,048-component vector per page and one per query. See the [model report](https://arxiv.org/abs/2601.04720). The word *typed* below always means that the second model saw the words of the question. Both models saw images of all candidate pages. The two rankings combine by adding the reciprocals of one plus each one-based rank, breaking ties in source order.

For books the candidate set includes **all 5,657 pages every time**. The same wide Ink writer with a Qwen3-VL-8B backbone receives the selected image and the pictured question, with no answer list or catalogue. A right string from another page does not establish that the intended source was found. The last two columns separate those outcomes. All answers stopped.

| Search | Web page /512 | Entry page /384 | Book page /72 | Exact answer /72 | Both /72 |
|---|---:|---:|---:|---:|---:|
| Visual directory | 485 | 11 | 15 | 23 | 15 |
| External, picture | 420 | 108 | 33 | 55 | 32 |
| Visual + picture | 480 | 86 | 33 | 53 | 32 |
| External, typed | 482 | 162 | 24 | 48 | 24 |
| Visual + typed | 497 | 130 | 32 | 50 | 32 |

On the 512 photographs the typed combination corrected 16 of the native reader's misses and lost four hits. Against the external typed channel it gained 20 and lost five. Paired differences were +2.34 percentage points (95% interval +0.78 to +4.10) and +2.93 (+1.17 to +4.88). On the books the joint endpoint gained 18 and lost one against native, and gained ten and lost two against external typed. Differences were +23.61 points (+15.28 to +33.33) and +11.11 (+4.17 to +19.44). The four lower bounds clear the [prespecified criterion](protocol.md) for the typed route. The picture combination lost five net Web pages against native and tied its external component on the joint book endpoint.

The improvement depends on what the user needs. The combination found the right page and answer on 20/40 Chinese and 12/32 English questions. Its top five suggestions contained 59/72 target pages. The writer already returned all 32 exact answers on the occasions where this rule ranked the right source first. Source ranking accounts for all 40 remaining joint failures, including 18 answers that happened to agree with the key. Locating exact English dictionary entries was different. The typed external model alone did better. Even the full collection and a named volume can favor different rules.

| With the book specified | Exact entry page /384 | Question page /72 | Top five question pages /72 |
|---|---:|---:|---:|
| Visual directory | 0 | 16 | 30 |
| External, picture | 212 | 66 | 71 |
| Visual + picture | 99 | 65 | 70 |
| External, typed | 267 | 55 | 69 |
| Visual + typed | 131 | 57 | 68 |

These are previously studied collections. The [earlier 16/72](../reading-library/books.md) was measured within the specified book. The 15/72 starting point in the first table searches the whole shelf without that hint. Only the latter was paired with free writing here. The questions were written after examining the sampled pages. A question can have several valid source pages. Intervals resample questions within edition, conditional on these collections. They do not cover new books or variation in pretrained models. The complete per-edition ranks and intervals appear in the [results](result.json).

## Work and verification

The 81,932,350-parameter reader and the 2,127,532,032-parameter encoder ran separately on a single RTX 4090 D. The external checkpoint occupies 4,271,028,116 bytes. Its 5,657 book vectors occupy 46,342,144 bytes in memory. Encoding the rendered books and their source preparation took 2,089.47 s. Encoder medians for a pictured and a typed book query were 26.5 and 13.8 ms. The whole board registered 466.67 kJ across startup, the two image collections and both versions of all 968 questions. This includes other board activity. These times exclude the answering model. The [compiled native search](../ordered-postings/) is measured separately.

All 360 logical answers reduced to 155 different question and source pairs. Exactly 43 earlier calls could be reused. The other 112 took 187.12 s in aggregate, with median 1.62 s. The writer process exited with an error after 278.83 s when list-valued JSON was compared to tuple-valued decisions. Both archives had already been closed. The [CPU verification](../../../research/reading_shelf/close.py) checked those unmodified archives, every question raster, the 147 selected page images, all output files and all 362 new decisions before grading. The separate writer load time and board counter reading were lost. The [writer receipt](write.json) distinguishes process totals from verification. The [independent recount](recount.json) recovered all 1,424 retrieval cases, 15,647,760 ranked addresses and 30 intervals. No new answer was generated for the recount.

[Native run](native.json) · [Encoder](vectors.json) · [Orders](order.json) · [Writer](write.json) · [Scoring](result.json) · [Recount](recount.json) · [Program](../../../research/reading_shelf/)
