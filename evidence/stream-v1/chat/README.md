# Which conversations can the assistant learn from?

The [retained map](episodes.json) identifies **7,250,251 complete episodes** from 3,134,465 family keys. The sequences contain 1,202,685,532 positions, including prompts and role markers. The language model receives a loss on 645,488,908 tokens. Those include the model's own source requests, ordinary answers and stop symbols. Copies of the histories of earlier replies can appear as inputs.

| Training collection | Positions | Supervised positions |
|---|---:|---:|
| [Passage questions and conversations](spans.json) | 58,199,656 | 2,840,862 |
| [DuReader](passage.json) | 43,100,410 | 11,828,523 |
| [Source consultation, books and word history](shelf.json) | 171,734,323 | 29,399,486 |
| [Actual image readings](transducer.json) | 320,396 | 104,639 |
| [Simulated image roles](pictures.json) | 26,870,446 | 11,713,246 |
| [Translation](parallel.json) | 231,630,489 | 100,080,997 |
| [Synthetic arithmetic](numbers.json) | 18,887,203 | 9,125,911 |
| [School and reasoning questions](scholar.json) | 40,620,350 | 3,682,448 |
| [Curated instructions and dialogue](curated.json) | 60,994,950 | 33,358,675 |
| [BELLE](conversation.json) | 309,318,360 | 266,161,433 |
| [Further instructions](instruct.json) | 241,008,949 | 177,192,688 |

The [independent scan](audit.json) read the selected original rows and located every assistant role from the symbols. The 10,106,916 training addresses led to 9,579,639 distinct prefixes. Histories and earlier instructions can recur. Every **final** assistant prefix was unique. There were 1,029,273 supervised source requests. No family key or exact prefix through any assistant marker crossed into the 15,213 internal development episodes. The [screen](../episode-plan.md) removed nine candidate training episodes that shared earlier prefixes with development, six identical repeats and 11,127 rows with conflicting final answers. There were ten conflicting rows on development.

These are internal partitions. A family key may stand for a document, the first user question, a lexical family, a translation pair or a mathematical problem. There is only one development family of Everyday Conversations openings. A hash cannot detect every restatement of a question or every translation of a shared source. The primary [language examinations](../data-split.md) have a separate screen. The collections include previously published machine-generated instruction data, and the library and arithmetic questions include synthetic training prompts. There is no live teacher. The model and the private source files remain on the research workstation.

See [the assembler](../../../research/stream_episodes.py), [the independent scan](../../../research/audit_stream_episodes.py), [reference questions](../lexicon-plan.md) and [the ledger of image transcriptions](train-image-observations.json). The maps give eligibility. Their counts do not establish answer quality.

### Training order

One pass through all classes plus deliberate repeats and next-token rehearsal gives 1,626,187,868 input positions over 25,131 updates. The matched follow-up draws 553,804,366 positions over 8,546 updates per arm. The input counts exclude padding and the last target-only position of each episode. [Full exposure schedule](order.json) · [Objective](../adaptation-plan.md)

The [CPU assembly check](packs.json) reassembled all 100,524 shared and 34,184 matched packs and all development examples. It recovered 845,082,011 and 214,587,917 target positions respectively, including plain rehearsal. The largest relative difference between the stored update denominator and the sum of individual floating-point label weights was below seven parts per billion. The [checker](../../../research/verify_stream_packs.py) also probed 1,024 original corpus starts per schedule and recalculated every position of 35 whole packs directly from source offsets. This verifies inputs to training. It does not measure learned behaviour.
