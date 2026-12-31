# Locating an answer on a long page

After practice on long encyclopedia pages, a reader returned the right words from the right place for 44 of 66 pictured questions about storm reports. Its starting weights gave 26. Teaching the reader to choose a view explicitly had little effect on this task. A second model trained only to locate an answer within a view gave 45.

[Prospective comparison](protocol.md) · [Questions](questions.json) · [Original document addresses](documents.json) · [Probability law](locations.md) · [Output check](seal.json) · [All scores](result.json) · [Recount](verification.json)

The earlier [thirteen reports](../visual-desk/reports-result.json) revealed a selection problem. Of 26 author questions, 25 target passages could have been recovered from the camera's proposals. The application returned nine with both the right wording and the right location. We tested a change to training on a different set of reports.

## Two pictures of print

We rendered the complete second page of each of 33 National Hurricane Center reports at 144 dpi. A separate picture carried the question. The requests were written after reading the reports. Each pair asks about two distinct facts on a page. The report pages, question images and reference locations were fixed before fitting. These are PDF images, free of lens distortion. The questions are controlled and the chosen locations need not represent what a typical reader wants to know. This is a historical reading task.

| Method | Quoted | Exact | Located | Both | Two in one report | Seconds per question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Screenshots | 61 | 40 | 42 | 40 | 14 | 2.906 |
| Joint | 66 | 26 | 31 | 26 | 5 | 11.153 |
| Inside | 66 | 45 | 48 | 45 | 17 | 12.057 |
| Across | 66 | 44 | 47 | 44 | 16 | 12.601 |
| Displaced | 66 | 1 | — | — | — | 11.490 |

Each row covers the same 66 questions on 33 pages. Screenshots can decline a request. The other three readers always quote a passage. We require matching words after case, compatibility, edge punctuation and whitespace normalization. For location, we pair centres of the returned marks with printed reference rectangles, allowing at most one partner per mark in each direction. At least 80% of each side must have a partner. **Both** requires words and location together. The final column gives median warm latency on one CPU core. Failed inputs count as errors. The displaced row pairs Across with the next report in the same basin. It tests wording against the original reference. The coordinates no longer correspond.

The extra view objective gained one answer and lost two relative to Inside. Its estimated effect was −1.52 percentage points, with an interval from −6.06 to 3.03. Both variants recovered many answers missed by Joint. With another report in place of the original, Across matched just one reference.

| Across compared with | Gains | Losses | Change in points [95% interval] |
| --- | ---: | ---: | ---: |
| Inside | 1 | 2 | -1.52 [-6.06, 3.03] |
| Joint | 24 | 6 | 27.27 [12.12, 42.42] |
| Screenshots | 9 | 5 | 6.06 [-3.03, 15.15] |
| Displaced (exact only) | 43 | 0 | 65.15 [53.03, 77.27] |

Intervals use 10,000 paired resamples of complete reports within each basin. The primary comparison is Across against Inside on the joint criterion. Inside and Across saw the same training examples in the same order. The uncertainty covers reports at these fixed weights. It excludes variation from fitting again.

| Block | Questions | Method | Exact | Location | Both | Two right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Atlantic | 38 | Screenshots | 16 | 18 | 16 | 4 |
| Atlantic | 38 | Joint | 13 | 14 | 13 | 2 |
| Atlantic | 38 | Inside | 23 | 25 | 23 | 9 |
| Atlantic | 38 | Across | 23 | 24 | 23 | 9 |
| Eastern Pacific | 28 | Screenshots | 24 | 24 | 24 | 10 |
| Eastern Pacific | 28 | Joint | 13 | 17 | 13 | 3 |
| Eastern Pacific | 28 | Inside | 22 | 23 | 22 | 8 |
| Eastern Pacific | 28 | Across | 21 | 23 | 21 | 7 |

#### First gain · [EP11-1](https://www.nhc.noaa.gov/data/tcr/EP112024_Unnamed.pdf)

![Printed question EP11-1](specimens/gain-question.png)

**Inside** · different words · missed location · [EQG](specimens/gain-Inside.eqg)

![Original output pixels for EP11-1 by Inside](specimens/gain-Inside.png)

**Across** · exact words · correct location · [EQG](specimens/gain-Across.eqg)

![Original output pixels for EP11-1 by Across](specimens/gain-Across.png)

#### First loss · [EP09-1](https://www.nhc.noaa.gov/data/tcr/EP092024_Ileana.pdf)

![Printed question EP09-1](specimens/loss-question.png)

**Inside** · exact words · correct location · [EQG](specimens/loss-Inside.eqg)

![Original output pixels for EP09-1 by Inside](specimens/loss-Inside.png)

**Across** · different words · missed location · [EQG](specimens/loss-Across.eqg)

![Original output pixels for EP09-1 by Across](specimens/loss-Across.png)

The [example record](examples.json) uses the first directed changes in published order. Only the original question pixels and the selected answers are reproduced.

## The training comparison

[Clark and Gardner](https://aclanthology.org/P18-1078/) studied comparisons across paragraphs. Our reader makes an overlapping set of 960-mark inputs and assigns each possible answer start to exactly one view. Each view predicts both a strength and a distribution over quotes. The page assigns a view a weight proportional to its share of possible starts times the exponential of its strength. The model selects the address with the largest product of normalized view weight and local interval probability.

Starting from [Joint](../reading-windows/), we trained [Inside](Inside.json) to choose the correct interval within the view containing the true start. [Across](Across.json) also predicts which view owns that start. At inference all three choose from the whole page. They always attempt an answer. Screenshots runs the original English application.

The [training partition](course.json) contains 24,576 questions on 2,114 pages of four consecutive paragraphs from [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/). We used only previously admitted training paragraphs. In three passes each model made 8,688 updates on 73,728 question visits. The Inside and Across loops took 228.8 and 231.3 seconds respectively on one RTX 4090 D, excluding setup, data projection and scoring. Only terminal weights entered the comparison.

## Revisited encyclopedia questions

The [encyclopedia comparison](mechanism.json) uses 768 questions in 34 development articles. We formed longer pages and used typed streams here. A correct owner means the returned start belongs to a view that owns at least one reference start. An exact address must reproduce both boundaries. This check includes previously measured questions.

| Model | Read back | Exact words | Owning view | Exact address |
| --- | ---: | ---: | ---: | ---: |
| Joint | 768 | 323 | 694 | 291 |
| Inside | 768 | 605 | 724 | 600 |
| Across | 768 | 609 | 750 | 606 |

Across selected the right view more often than Inside, a gain of 3.39 points [2.20, 4.57]. The advantage fell to 0.78 points [−0.63, 2.18] when the reader had to identify both ends of the answer. Getting to the right region still leaves a choice of exact marks.

**Application decision.** Screenshots remains available unchanged. Across gave seven more joint answers than Screenshots on the Atlantic pages and three fewer on the Eastern Pacific pages. Its overall interval against Screenshots includes zero and it trailed Inside. It also took 12.60 seconds per question compared with 2.91 seconds for Screenshots.

The paired outputs [from the camera](pictures.json) used independent passes for each method. All 330 calls and 2,304 encyclopedia decisions were accounted for. A second implementation checked the matching, scores and 16 confidence intervals.

The [address identity](locations.md) describes a property of the training objective. Its assumptions do not imply an improvement on unfamiliar documents. The trained readers have 22,185,959 trainable parameters and use 31,612,127 parameters with the visual front end.
