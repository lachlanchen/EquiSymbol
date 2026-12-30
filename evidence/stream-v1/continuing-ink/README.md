# Can a writer put pieces of a story together?

Moving forward from the previous glyph helps a trained writer keep reading the page. It did little to improve answer quality compared with training a writer to choose a new address at every step. We kept the original reader for answering questions. The [interactive examples](../writing-application/) expose the two writers separately for inspection.

## Test on pictured stories

We supplied browser images of an English story section and its question from [FairytaleQA](https://aclanthology.org/2022.acl-long.34/). These are screen renders. A camera photograph of a curved or poorly lit book page poses additional problems. Each row below includes every eligible local question in 23 stories per split. Failed readings and unfinished replies score zero. The [registered primary score](protocol.md) is the best word F1 against the available reference answers, averaged over questions. Both it and normalized exact ignore ASCII punctuation, case and the English articles. Literal matching keeps these differences after the source whitespace convention.

| Reader and treatment | Validation F1 (%) | Normalized exact / 920 | Literal / 920 | Test F1 (%) | Normalized exact / 919 | Literal / 919 |
|---|---:|---:|---:|---:|---:|---:|
| Root, existing reader | 51.19 | 274 | 120 | 53.88 | 310 | 155 |
| Restart, choose again | 49.11 | 230 | 199 | 53.93 | 263 | 219 |
| Continue, allow a step forward | 49.76 | 261 | 200 | 53.24 | 292 | 219 |
| Continue, disable the step at inference | 7.30 | 21 | 20 | 7.73 | 19 | 17 |
| Continue, exchange the story | 8.28 | 14 | 14 | 8.02 | 16 | 14 |

For Continue minus Restart, the paired F1 differences were +0.66 points [−1.61, 3.12] on validation and −0.70 [−2.13, 1.04] on test. Against Root they were −1.43 [−3.96, 1.33] and −0.64 [−2.65, 1.41]. The page mattered. The advantage over a page from a different story was 41.49 [38.05, 45.85] and 45.21 [41.25, 49.33]. Each interval uses 10,000 paired story resamples at fixed weights. Continue gave a legible stopped answer to 96.41% and 95.97% of the requests. All 37 incomplete test answers stopped at the cap.

Removing the 46 questions per split studied in an earlier optical comparison left 874 and 873. Continue scored 49.70 and 53.28 on those questions, against 50.85 and 53.95 for Root. The separate set of 96 historical questions is descriptive only. The original [scores](result.json) include that set, typed controls, reference availability and the [independent recount](check.json).

## How much required more than a quote?

Raw spelling can exaggerate composition. This **exploratory** analysis followed the primary decision. On 362 test questions, no literal reference was a substring of the original passage or question or a complete answer in the two writing curricula. Continue matched 27 literally. Of these, 24 were one contiguous run in the passage after normalization, one occurred within a training answer, one was shorter than three normalized words and one required two runs. This is a minimum text cover. It does not establish which computations produced a particular answer.

A stricter check asks that **every** accepted reference contain at least three normalized words and occur as no single run in the normalized page, question or any individual training answer. This leaves 180 validation and 184 test questions. Continue matched 1 and 2 after normalization (1 and 1 literally). Restart matched 4 and 1 (4 and 0 literally). Root matched none. All credited answers here survived removal of previously studied questions. These counts describe an open problem in writing beyond one passage interval. A reader can use the correct story and still fail to synthesize the requested information.

The [first count](constructions.json) and the [normalized count](pieces.json) are reproducible from the private saved records with `python -m research.continuing_ink.constructions` and `python -m research.continuing_ink.pieces`. The second count tests training substrings, allows reordered and repeated source runs, and records new words separately. For the displaced control the construction criterion still refers to the original question and story. Neither count is an estimate of all exposure in earlier pretraining.

## Model, cost and evidence

The fixed reader and camera account for 32,165,390 parameters. The [writer](method.md) adds 6,634,704, giving 38,800,094 with one writer. The [address calculation](addresses.md) preserves alternative occurrences of the same drawing. Both writers predict future visual codes during training. The experiment isolates the address change and cannot identify the contribution of that shared prediction loss.

Both fits used two passes through 107,399 CoQA rows followed by twelve through 6,395 story questions. We excluded 48 historical training stories, checked question and section overlap and retained only complete training answers within the cap. See the [source counts](source.json), [schedule](training.md) and [preflight](preflight.json). Each fit took 20,465 updates and 6,220,614 supervised glyph decisions including stops on one RTX 4090 D. [Restart](restart.json) took 394.77 s with 114.37 kJ at the board and [Continue](continue.json) 387.22 s with 113.74 kJ. Peak device allocation was 3.03 GiB. These readings exclude earlier reader training and host power.

The [joint evaluation](read.json) loaded both writers and reused reader features. It took 1,267.13 s with 123.22 kJ at the board. Median test time including the reader was 90.04 ms for Continue and 48.29 ms for Root. The [output checks](seal.json) and recount cover all 17,415 answers across nine conditions per question. The primary comparison and exploratory counts use the original frozen responses throughout. The stories, private response ledgers and local checkpoints stay on the workstation.
