# Reading numbers across a printed passage

A reader trained to select and combine marks on the page answered **6,513 of 9,536** original development questions exactly. Removing its three arithmetic operations at inference left 3,565 exact answers. On 383 questions presented as two images it gave 257 exact answers. Giving it the right question with another passage cut this to 30.

[Dua et al.](https://arxiv.org/abs/1903.00161) introduced DROP for questions that can require both reading and computation. [Andor et al.](https://arxiv.org/abs/1909.00109) trained a program selector on final answers. [Ran et al.](https://arxiv.org/abs/1910.06701) related numerical mentions by comparing values. Here the inputs to the learned relation are addresses on a strip of glyphs. The same passage can present a number to the reader twice as it moves the reading window. Giving each printed occurrence one address removes this source of multiplicity, while retaining repeated occurrences at different locations. [Derivation and machine checks](law.md).

## Learning from the final answer

A shared neural reader assigns probability to quotations, literals, numerical mentions, complements to 100, sums and absolute differences. Exact decimal arithmetic is fixed. The model must pick the operation and the operands. Training adds the mass of routes that give the labelled answer. There is no label for the intended calculation. During inference the writer pools arithmetic routes that print the same number and retains a strongest witness. A correct answer can have a spurious witness.

We initialized both fits from [the cited passage model](../direct-reader/cited.json). Order has access to ranks of the proposals by value. Places receives zeroes in the same channels. Both use the same address, language and optical features. The input budget is 4,096 passage marks, 256 question marks and up to 80 numerical sites. Each fit used 68,897 of 77,409 training questions on each of four passes, in the same order. Training took 508.0 and 513.4 seconds on one RTX 4090 D.

Each fit took 17,144 optimizer steps. Of the 68,897 training questions with an available route, 44,650 carried a numeric answer, 23,465 a single span and 782 a date. No multiple-span answer was retained for training. Development includes every original question, including the categories the writer cannot fully express.

The initial resource check stopped before training because the requested 21 GiB of host memory exceeded the 20 GiB limit. Both fits ran under that limit. The first attempt to assemble development stopped on a repeated question ID. Two different questions in one paragraph share that ID. The [occurrence index](../../../research/paragraph_arithmetic/occurrence.py) gives the second a distinct address while preserving both questions, order and annotations. The failures and their log hashes are recorded [separately](admission.json).

## Full development set

Each match uses the official normalization and the best score across alternative annotations. Exact and F1 are percentages. The answer categories use the primary annotation. Subject, overlap and value rows are separate views of the same set. Distinct wording excludes a repeated training paragraph or a repeated paragraph and question. A new wording can concern a familiar subject. The backbone has seen earlier language data.

| Questions | Count | Paragraphs | Places exact | % | F1 | Order exact | % | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All questions | 9,536 | 582 | 6,513 | 68.30 | 71.28 | 6,540 | 68.58 | 71.53 |
| Number | 5,850 | 573 | 4,299 | 73.49 | 73.50 | 4,310 | 73.68 | 73.68 |
| One span | 2,962 | 489 | 2,087 | 70.46 | 74.59 | 2,102 | 70.97 | 74.90 |
| Multiple spans | 567 | 244 | 54 | 9.52 | 36.29 | 53 | 9.35 | 36.28 |
| Date | 157 | 89 | 73 | 46.50 | 52.69 | 75 | 47.77 | 55.17 |
| Sports | 2,796 | 188 | 1,898 | 67.88 | 69.95 | 1,902 | 68.03 | 69.98 |
| Other subjects | 6,740 | 394 | 4,615 | 68.47 | 71.83 | 4,638 | 68.81 | 72.17 |
| Distinct wording | 9,386 | 570 | 6,425 | 68.45 | 71.39 | 6,447 | 68.69 | 71.60 |
| Absent value | 1,949 | 326 | 1,748 | 89.69 | 89.69 | 1,747 | 89.64 | 89.64 |
| Remainder | 7,587 | 573 | 4,765 | 62.80 | 66.55 | 4,793 | 63.17 | 66.88 |

The primary contrast compares Order with Places on all 9,536 questions. Places was selected under the [predeclared rule](protocol.md). Adding rank channels gained 291 answers and lost 264. The resulting 0.28 percentage point improvement has a 95% interval from −0.23 to 0.81. We therefore retained Places. Its 26,232,004 parameters include 21,739,748 inherited parameters. Both fits updated every parameter. Twelve development paragraphs repeated training wording, with one repeated paragraph–question pair. Across development 3,019 questions reused training wording without requiring the same paragraph.

### What the computation contributes

Masking removes the two binary operations and the complement at the same weights. Single retains the strongest individual calculation instead of pooling calculations that agree. Both comparisons concern decoding. The absent-value subset requires unambiguous numeric references, no match among the literal answers or the numbers recognized anywhere in the complete passage and question, and at least one permitted calculation on the visible page. This last condition selects questions that can be solved with the available operations.

| Set | Contrast | Gains | Losses | Exact change, pp [95%] | F1 change, points [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| All questions | order − order masked | 3012 | 72 | 30.83 [28.15, 33.41] | 30.65 [27.97, 33.24] |
| All questions | order − order single | 13 | 12 | 0.01 [-0.09, 0.11] | 0.01 [-0.09, 0.11] |
| All questions | order − places | 291 | 264 | 0.28 [-0.23, 0.81] | 0.25 [-0.28, 0.77] |
| All questions | places − places masked | 3010 | 62 | 30.91 [28.23, 33.47] | 30.74 [28.05, 33.30] |
| All questions | places − places single | 13 | 8 | 0.05 [-0.05, 0.17] | 0.05 [-0.05, 0.17] |
| Number | order − order masked | 3001 | 69 | 50.12 [46.19, 53.96] | 49.88 [45.95, 53.72] |
| Number | order − order single | 13 | 12 | 0.02 [-0.15, 0.19] | 0.02 [-0.15, 0.19] |
| Number | order − places | 159 | 148 | 0.19 [-0.45, 0.82] | 0.18 [-0.46, 0.81] |
| Number | places − places masked | 3000 | 60 | 50.26 [46.37, 54.02] | 50.01 [46.12, 53.76] |
| Number | places − places single | 13 | 8 | 0.09 [-0.09, 0.28] | 0.09 [-0.09, 0.28] |
| Absent value | order − order masked | 1747 | 0 | 89.64 [86.97, 91.89] | 89.64 [86.97, 91.89] |
| Absent value | order − order single | 0 | 2 | -0.10 [-0.26, 0.00] | -0.10 [-0.26, 0.00] |
| Absent value | order − places | 27 | 28 | -0.05 [-0.79, 0.68] | -0.05 [-0.79, 0.68] |
| Absent value | places − places masked | 1748 | 0 | 89.69 [87.02, 91.93] | 89.69 [87.02, 91.93] |
| Absent value | places − places single | 0 | 1 | -0.05 [-0.17, 0.00] | -0.05 [-0.17, 0.00] |
| Remainder | order − order masked | 1265 | 72 | 15.72 [14.28, 17.21] | 15.50 [14.07, 16.98] |
| Remainder | order − order single | 13 | 10 | 0.04 [-0.08, 0.17] | 0.04 [-0.08, 0.17] |
| Remainder | order − places | 264 | 236 | 0.37 [-0.24, 1.00] | 0.32 [-0.30, 0.97] |
| Remainder | places − places masked | 1262 | 62 | 15.82 [14.38, 17.28] | 15.60 [14.17, 17.05] |
| Remainder | places − places single | 13 | 7 | 0.08 [-0.05, 0.23] | 0.08 [-0.05, 0.23] |

The intervals resample complete paragraphs 10,000 times with replacement and weight questions equally within each resample. Gain and loss counts refer to exact answers. Secondary comparisons share the same data.

### From two pictures

Paragraphs were ordered by a hash of their source IDs before prediction. The first 192 contributed 383 questions, at most two each. Pictured uses the visible passage and question in a separate typeface. Displaced keeps the question and moves to the next paragraph. Unreadable pictures remain in the denominator. These are typeset images, with no claim about camera photographs.

| Reader | Input | Exact | % | F1 |
| --- | ---: | ---: | ---: | ---: |
| Places | Typed | 255 | 66.58 | 69.33 |
| Places | Pictured | 257 | 67.10 | 69.81 |
| Places | Displaced | 30 | 7.83 | 8.42 |
| Order | Typed | 254 | 66.32 | 69.08 |
| Order | Pictured | 252 | 65.80 | 68.47 |
| Order | Displaced | 26 | 6.79 | 7.37 |

| Contrast | Gains | Losses | Exact change, pp [95%] | F1 change, points [95%] |
| --- | ---: | ---: | ---: | ---: |
| order pictured − order | 2 | 4 | -0.52 [-1.82, 0.78] | -0.61 [-1.83, 0.52] |
| order pictured − order displaced | 231 | 5 | 59.01 [53.13, 64.75] | 61.10 [55.35, 66.76] |
| order pictured − places pictured | 10 | 15 | -1.31 [-3.92, 1.31] | -1.34 [-3.90, 1.23] |
| places pictured − places | 4 | 2 | 0.52 [-0.78, 1.83] | 0.48 [-0.78, 1.78] |
| places pictured − places displaced | 234 | 7 | 59.27 [53.39, 64.92] | 61.39 [55.71, 66.84] |

Places gained 234 exact answers and lost seven against displaced pages. Compared with these same 383 questions in the typed condition it gained four and lost two. The two recorded image runs, including displacement, took 3,338.9 and 3,372.0 seconds for 766 requests each. This includes the optical path. Using already prepared typed strips and batch execution, the full 9,536 took 23.4 and 23.2 seconds respectively. The difference includes input preparation and batching, so it cannot be attributed solely to the neural network.

## Following an answer back to the marks

Places emitted the following actions on the full set. The success column measures the final printed value or quotation. The operation itself received no gold annotation.

| Action | Used | Exact | Exact, % |
| --- | ---: | ---: | ---: |
| complement | 1124 | 1060 | 94.31 |
| difference | 2395 | 1873 | 78.20 |
| literal | 1272 | 681 | 53.54 |
| quote | 4050 | 2538 | 62.67 |
| read | 106 | 64 | 60.38 |
| sum | 589 | 297 | 50.42 |

The cases below are the first hit and miss in each predefined order. Indices begin at one in the full development file. The final column gives the start of the answer packet's SHA-256. Source pages, licensed wording and full outputs stay in the local archive.

| Case | Question | Action | Answer | Packet |
| --- | ---: | ---: | ---: | ---: |
| absent hit | 11 | difference | Exact | `8a91f1433215` |
| absent miss | 155 | difference | Miss | `daff4c6a3371` |
| pictured hit | 5831 | quote | Exact | `eea6f67b0158` |
| pictured miss | 1775 | quote | Miss | `841985d16d97` |

On the first absent-value success the reader selected the two relevant yardages and subtracted 29 from 80. It wrote 51. On the first failure it read both numbers correctly but subtracted 3,183 from 5,389, mixing personnel categories. The reference requires the total of 14,506 less 5,389. A faithful rendering of the wrong operands gives a precise wrong answer.

On the first pictured success, a short form of a team name matched an alternative reference. On the first miss, a question about employment in 1955, the reader chose the wrong sector. Both answers were quotations. Both selected image spans required recognition before the model could write the quotation in its own alphabet.

The high score on reachable absent values (1,748/1,949) does not cover arbitrary computations. Even with other operations active, only 54 of 567 multiple-span questions matched. One quotation cannot generally supply several disjoint pieces of evidence. The [source archive](https://registry.opendata.aws/allenai-drop/) from Dua and colleagues includes its CC BY-SA 4.0 notice. This analysis publishes aggregate results and addresses.

The [joint release](freeze.json) binds the original free outputs. The [independent verification](verification.json) covers 9,536 questions and 50 intervals. The [result](result.json), [input coverage](course.json), [pictured subset](panel.json) and [code](../../../research/paragraph_arithmetic/) give the exact counts, overlaps and choices for each reader. The selected reader met all five criteria for optional use.
