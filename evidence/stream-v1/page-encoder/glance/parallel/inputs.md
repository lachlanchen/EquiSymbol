# Matched reading questions in two Chinese prints

The [prospective comparison](plan.md) separates three sources of accuracy on pictured Chinese text. Rehearsal adds more views of the same questions. Broader supervision supplies different documents and questions. Paired training asks the reader to distribute probability over the same **locations** after the ink changes.

## The same locations in two images

We keep the question unchanged. For each passage the first layout prints the original. The second changes the typeface and exchanges single characters only where the simplified and traditional dictionaries each give exactly one partner and the pair is disjoint from every other retained pair. There are 3,679 such pairs. Some substitutions can depend on word sense in ordinary use. This is a controlled intervention on character appearance. It does not produce an edited literary edition. Since the change is its own inverse, every offset remains addressable in both pictures.

There are 30,146 Chinese training questions. The two views change the form of 2,951,029 character occurrences across the repeated passages. Every one of the 50,871 accepted locations survived both printings. The registration requires the actual physical answer to occupy exactly the set of accepted positions in each training view. A second source check reads both bitmap sequences, the complete intervals, the recurring relative positions in a systematic sample, and the schedule. Development answers are stored separately.

| Source | Questions examined | Admitted | Use |
|---|---:|---:|---|
| SQuAD | 57,820 | 57,820 | Original signed training views |
| CMRC | 9,622 | 9,608 | Original questions, references and any preceding instruction |
| DRCD train | 26,936 | 20,538 | Additional questions from traditional Chinese material |
| DRCD development | 3,524 | 606 | Reporting only, 125 articles |

Fourteen earlier CMRC questions shared long passage fragments with an exclusion set. All were removed from the continuations. The starting network had already trained on the old roster. The [admission record](enrollment.json) gives counts after each exclusion, including the 2,903 development questions withheld by the existing reservation filter and 15 further cases with missing font coverage. The [DRCD release](https://github.com/DRCKnowledgeTeam/DRCD) was made by Delta Electronics, Inc. from Wikipedia and is offered under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). See [Shao and colleagues](https://arxiv.org/abs/1806.00920). Training and development passages and rendered pages remain local.

For supervision we pair Noto Sans CJK Medium with Noto Serif CJK SemiBold. The reporting pair is Noto Serif CJK Regular and Noto Sans CJK Light, using the Traditional Chinese face of the latter. The reader receives glyph images. The training corpus, OpenCC conversion tables and character labels are unnecessary at prediction time.

## Exposure and cost controls

[Screening](exposure.json) scanned the retained 14,692,328,578 characters of the earlier visual pretraining archive. In the 167 eligible development passages, 83 of the originals matched a Chinese Wikipedia passage on at least one run of 47 consecutive letters, marks or numbers after one-character case folding and dropping other categories. The alternative view changes which runs can be found. Of 606 questions, 299 have a match on the original and 158 on the alternative version. The checks leave 208 questions with no detected match on either version, including 144 across 40 articles for which all eligible paragraphs passed. These are sensitivity checks on the same development set. Earlier evaluations elsewhere in the project, shorter matches and other kinds of overlap remain possible. The protected DRCD test pool is excluded.

Each [schedule](schedule.json) covers 472,448 presentations, 286,444,800 padded input cells and 14,830 updates. Rehearsal fills additional slots by length, using 16-cell bands and at most eight extra repetitions per CMRC question per epoch. It sees 271,684,722 actual input cells against 271,483,020 for the other two conditions. The last two share every training input, update and ordering. Only the [agreement term](agreement.md) changes.

The [input audit](preflight.json) checks every original question and every alternate printing before training a continuation. The registered comparison reads 4,523 page and question pairs, including 606 DRCD erasures. A further 2,229 controls retain the two earlier MLQA erasure tests. In every erasure, question locations remain visible, but their image measurements and cross-field repeat cues are zero. All weights and answers are recorded before grading. The joint claim requires improved Chinese answers and preservation in English. A separate comparison to the full reader uses the original mixed-print margins of three percentage points for individual answers and five for both questions together, the three-point margin on the additional articles and the question-erasure check. Equal image addresses with the wrong answer are errors.
