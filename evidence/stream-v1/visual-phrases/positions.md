# How much of a picture needs full attention?

[Study design](protocol.md) · [Endpoint identity](theory.md) · [Training geometry](course.json) · [Training interval count](addresses.json) · [Initialization](initial.json) · [Resource trial](trial.json)

A page can have fewer positions for global attention than for pointing. Across 335,002 training requests, the phrase reader maps 243,335,268 glyphs to 75,826,913 positions, including control positions. It keeps a source address for each glyph. There are 6,652 requests longer than the original 512 positions. The longest sequence has 888. The last position embedding repeats in the extension. This 3.21-fold reduction in length does **not** measure total inference time.

Of 471,492 valid answer intervals, 459,281 start at a run boundary or immediately after the associated space and end at a run boundary. Even with that allowance, 4,581 questions lose every valid answer if the reader can only return complete runs. On questions with multiple answers a single surviving interval is sufficient. When two questions share a passage, 43,591 of 45,842 pairs can still be answered in full. These are geometric possibilities under training alignment, before errors in recognition or interpretation.

| Training collection | Questions | Glyphs | Global positions | Over 512 | All answers lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| SQuAD | 57784 | 39396749 | 9551235 | 0 | 1712 |
| CMRC | 9608 | 4914028 | 3703288 | 1797 | 384 |
| DRCD | 20537 | 9310195 | 7095675 | 1545 | 580 |
| NewsQA | 70116 | 67116333 | 17790565 | 0 | 244 |
| NaturalQuestionsShort | 95757 | 59708780 | 19010170 | 2550 | 108 |
| HotpotQA | 59946 | 52303489 | 14091939 | 0 | 1153 |
| AdversarialQA | 7068 | 6481129 | 1580197 | 0 | 81 |
| DuReader | 14186 | 4104565 | 3003844 | 760 | 319 |

The reader allocates each endpoint's run mass over the underlying marks before scoring intervals. On the first 32 real layouts from each collection, synthetic endpoint scores at two scales and an independent double-precision summation recover the original log masses within 0.000006. The check covers 170,667 marks in 62,306 groups. Interval constraints and the interaction term come afterwards.

The original [multilingual model](protocol.md) contains 117,653,760 parameters, including a word table of 96,014,208. Training observations select the visual lexicon. It has 32,768 entries, 134,519 marks and 11,190 distinct shapes. The derived table has 3,145,728 discrete assignments. The retained reading core has 11,092,964 floating weights, before adding the visual front end, spelling system and pen. We charge the discrete assignments separately even though they stay fixed. The preliminary memory trial took 8.83 GB of device allocations on a single RTX 4090 D. It used training examples only.
