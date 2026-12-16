# Locating the subject in a visual request

[Protocol](protocol.md) · [Layer](../../../equisymbol/visual_subjects.py) · [Earlier query](../asking-with-ink/) · [How the 256 characters were assessed](../page-encoder/writing/library/)

## A boundary layer with 8,688 parameters

The model accepts the reader's existing 128-channel visual projection and the geometry of the complete strip. It never receives a list of candidate words. A 24-channel block uses local sampling and global attention at five successive scales. The block shares its parameters across scales. Start and end features, their inner product and a length term select one interval of up to 96 glyphs. What leaves this layer is a slice of the original pictures. The reference index sees that slice once.

The corpus contains [2,651,441 training requests](../illustrated/referents/books.json). The first epoch replays the order of the [single query](../asking-with-ink/fit.json). We trained for two epochs in all, using every alternative in the likelihood and selecting the final state. The query used one epoch. The comparison measures the combined effect of changing the architecture, initialization, training duration and learning rate.

## Title selection

| Requests | Number | One query | Boundaries | Gains | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 102,634 | 38,650 | 97,933 | 59,955 | 672 |
| Single glyph | 13,114 | 5,049 | 12,875 | 7,842 | 16 |
| Longer title | 89,520 | 33,601 | 85,058 | 52,113 | 656 |
| One input field | 99,592 | 37,922 | 94,999 | 57,741 | 664 |
| Two input fields | 3,042 | 728 | 2,934 | 2,214 | 8 |

[Selections](intervals.json) were locked before matching the [annotated answers](titles.json). The repeated development panel gave 95.42% exact, above both the 80% threshold and the required ten-point gain. No dictionary or spelling correction contributed to selection.

## Answering a question with historical illustrations

The 256 families in this repeated comparison each supply two languages and two orders for the pictures. Credit requires the right article, name, pronunciation with tone, both original pictures in the requested order and a natural stop. It does not certify the rest of the prose. Each language has 512 requests. The last column requires all four for the same character.

| Condition | Right article English | Right article Chinese | Complete English | Complete Chinese | Complete of 1,024 | All four of 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Guided alone | 94 | 0 | 83 | 0 | 83 | 0 |
| One learned query | 326 | 49 | 197 | 19 | 216 | 5 |
| Boundary layer | 512 | 352 | 281 | 136 | 417 | 37 |
| Given article | 512 | 512 | 281 | 196 | 477 | 62 |
| Earlier pointer and larger writer | 512 | 422 | 334 | 214 | 548 | 95 |

The boundaries opened 917 pages. Of these, 53 belonged to a different entry. The writer completed 417 requests, 408 of which also passed the original citation check. Compared with one learned query, it gained 84 and lost none in English, a rise of 16.41 percentage points [12.30, 20.70]. It gained 119 and lost two in Chinese, a rise of 22.85 [17.97, 27.93]. Overall, the gain was 19.63 points [15.72, 23.63]. The paired 95% intervals resample whole families 10,000 times.

In English the compact system matched every success with the article given. In Chinese it lost 60, a change of −11.72 points [−15.43, −8.20]. This exceeds the three-point tolerance in the protocol. The system also gained 27 and lost 158 against the earlier dedicated pointer and larger writer. Both the selection and the writing model differ in this comparison.

**Decision.** The visual boundary layer passed title selection and missed the overall illustrated task requirement. We retain the earlier system for complete illustrated answers. Even when given the right article, this compact writer missed 547 requests. Improving subject location alone cannot recover those answers.

## What the complete system costs

[Training](fit.json) ran for 20,728 updates on one RTX 4090 D in 155.85 seconds. Peak live tensors used 1.25 GiB, and the board counter rose by 22.47 kJ. The 36,000-byte file holds the learned layer and a check on its optical projection. Loading the original line camera, question model, compact writer and new subject layer together costs **20,740,921 learned parameters**. The private dictionary has a 212,910,080-byte index and 110,539,648 bytes of pictures. These storage requirements matter even when the number of learned weights is small.

During the [illustration run](illustrations.json) the 1,024 visits took 28.41 seconds, including 5.39 seconds in the collection. Median visit time was 28.16 ms. The writer drew 917 replies in batches, taking 43.22 seconds with recording. The complete collection run before grading took 107.20 seconds. Every actual writer call stopped naturally. The other 107 requests missed the index and count as failures. The study includes no matched latency comparison against an external generator.

[Image readings](reading.json) · [Paired results](result.json) · [Independent count check](verification.json). Every comparison uses the original questions. The [recount](../../../research/asking_with_ink/recount.py) reconstructs membership in the original endpoint sets and verifies all 12 intervals from the private records. Underlying books and individual responses remain private.
