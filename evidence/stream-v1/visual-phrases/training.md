# What changes when the shapes have the right meanings?

[Plan](protocol.md) · [Training course](course.json) · [Initial dictionary](initial.json) · [Exported parameters](release.json) · [Training code](../../../research/visual_phrases/train.py)


A photograph can preserve the difference between two similar marks even when their digital spelling is unavailable. The reading problem here is narrower. Given a rendered paragraph and a question, the reader must identify the two ends of the answer in the picture. It may choose an endpoint inside a group of marks. We can check the picture independently of the spelling.

We fitted a visual dictionary on training questions and passages. A key is a sequence of observed shapes, with a space where applicable. A dynamic program finds the highest-scoring path through those keys and uncovered marks. A reading records all original positions, including spaces and unknowns. Attention operated on 75.8 million positions for 243.3 million input marks per pass. [Restricting the endpoints to whole runs](positions.md) would have made 4,581 training questions impossible to answer exactly.

Both networks start with transformer blocks from [multilingual MiniLM](https://huggingface.co/microsoft/Multilingual-MiniLM-L12-H384/tree/6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf). We represent each vocabulary entry by 96 one-byte indices into learned tables. Bound assigns the original representation to its visual key. Permuted shuffles assignments before learning. The two networks share the same initial contextual layers, training schedule and answer objective. We gradually removed alternate transformer blocks during the first traversal and trained the remaining six for two more. At inference the spelling module follows selection. No external language model supplies answers.

Each training run processed 335,002 real questions in each of three traversals for 32,388 updates on one RTX 4090 D. The protocol specified the last checkpoint. No score on the 385 evaluation articles selected a checkpoint. The following counts are training observations during optimization. Both refers to pairs of distinct questions sharing a source, out of 45,842 per traversal.

| Mapping | Pass | Locations | Both | Interval loss (nats/question) |
| --- | ---: | ---: | ---: | ---: |
| [Bound](bound.json) | 1 | 170,379 | 12,965 | 2.2527 |
| [Bound](bound.json) | 2 | 189,567 | 15,061 | 1.7257 |
| [Bound](bound.json) | 3 | 205,300 | 17,641 | 1.4804 |
| [Permuted](permuted.json) | 1 | 112,286 | 5,404 | 3.4646 |
| [Permuted](permuted.json) | 2 | 152,215 | 9,195 | 2.4128 |
| [Permuted](permuted.json) | 3 | 167,807 | 11,265 | 2.1218 |

The full system has **20,519,132** learned entries. We include 3,145,728 one-byte choices, all 17,373,404 floating-point parameters, both sides of visual reading and writing, and the optional spelling network. The exported model uses 89,198,994 bytes, or 106,595,628 with the drawing alphabet and fonts. This accounts separately for fixed shape assets. The model does not need the multilingual checkpoint once exported.

Bound took 659.8 seconds and 189.72 kJ. Permuted took 658.8 seconds and 189.62 kJ. Both reached 8.22 GiB peak allocated GPU memory. Energy is the change in the board counter over fitting, including other activity on that board. The figures exclude pretraining, preparation, the initial timing trial and evaluation.
