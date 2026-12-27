# Can one reader return a passage or select an alternative?

With one set of weights the visual reader found both answers in two different prints of **82 of 275 passages**. A reader that finished learning quotation before it started to learn selection managed 44. On a second task, the same new model selected 1,199 of 1,819 alternatives correctly in both prints. The old selection specialist found 1,205.

The exam passages remain a weakness. A single additional success would have met the quarter criterion. The comparison with the 8B reader on exams also missed our tolerance. Use the [research interface](../../../docs/leaf.md) to inspect the source for yourself.

## One set of allowed locations

The eye locates and reads marks. A passage answer starts on one mark and ends up to 127 positions later. Each printed alternative adds a leading marker. In a question with alternatives, the reader can point to that marker and recover the entire field. The same two numbers per position score both types of answer. The structure of the page determines the legal locations. The marks that leave the model come from the original image.

In [Transfer](transfer.json) a student must also predict where an intact specialist would look, from a version of the sheet missing a fifth of the passage. It receives no correct answer as input. This tests a form of predictive supervision. The two specialists were trained on answers. The [training design](protocol.md) describes the relation to joint embedding prediction and the extra cost of the specialists.

The student does not need a list of all possible intervals to learn from this target. For any law on legal intervals, the expected sum of the two scores is the sum of their expectations against the start and end marginals. The legal partition is the same for every target. Two laws induce identical cross-entropies for every such reader if and only if both marginals match. At length 512 we can convey 57,408 scores as 1,024 target masses. This tells us exactly where the saving stops. A feature that depends on the joint start and end can distinguish teachers that agree on both margins. [Lean proof](../../../research/formal/UnitedReading.lean) · [Kernel check](proof.json)

## How much was retained?

Both prints had to be right. For the first two rows the reader had to answer **two different questions** about the same passage. The last row is part of the third.

| Panel | Count | Plane 8B | Whole | Sequential | Mix | Transfer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BiPaR novels | 182 | 44 | 56 | 36 | 58 | 59 |
| C³ exam passages | 93 | 18 | 19 | 8 | 19 | 23 |
| C³ with alternatives | 1,819 | — | — | 1,205 | 1,202 | 1,199 |
| Answer absent verbatim from passage | 1,438 | — | — | 891 | 911 | 902 |

Whole is the earlier quotation specialist. Sequential is the earlier Full reader and retained the same choice on all 3,638 original choice pictures. Plane was scored on the content of its answer. The small readers also had to return the correct glyphs from the correct locations. On single images, Transfer answered 430 of 728 novel pictures and 194 of 372 exam pictures, against 398 and 190 for Plane and 403 and 185 for Whole.

* **Training order.** Against Sequential the improvement in complete passages was 12.64 percentage points in novels (paired 95% interval 7.14 to 18.13) and 16.13 in exams (7.53 to 24.73). Sequential also restarts its optimizer. The comparison changes both schedule and supervision.
* **Prediction.** Against Mix, Transfer's differences were +0.55 points for novels (−3.30 to 4.40), +4.30 for exams (−1.08 to 10.75) and −0.16 for alternatives (−2.05 to 1.73). The data do not establish an improvement from the extra supervision.
* **Scale.** Against Plane the differences were +8.24 points for novels (1.10 to 15.38) and +5.38 for exams (−6.45 to 16.13). The second interval permits a loss of more than five points. The exam score of 23 also fell short of 24. All three joint runs missed at least one criterion.
* **Controls.** Transfer lost 0.33 points on alternatives relative to Full (−2.36 to 1.65), within the three-point tolerance. Without a question it solved 893, without a passage 644. On quotation the parser rejected every erasure before selecting a span. That control tests the parser. It cannot establish how well the language model infers missing evidence.

## Cost and evidence

[Mix](mix.json) and Transfer each made 18,726 updates and saw 240,408 presentations over three passes. Both learned 78,364,418 parameters from the same public PERT initialization. The reader has 85,836,590 numbers including buffers and the eye. The new fits took 14.8 and 30.8 minutes on one RTX 4090 D, with about 256 and 548 kJ at the board. These figures exclude earlier pretraining, the teachers' own fits and data preparation.

These are repeated development comparisons. The [cross-course screen](screen.json) retained all 275 passages. Pretraining exposure remains unknown. We resampled entire passages 10,000 times for each paired interval. The panel size reflects earlier screening and layout limits, so these rates apply to the admitted sheets.

[Protocol](protocol.md) · [Training and evaluation](../../../research/united_reading/) · [Reader](../../../equisymbol/united.py) · [42,642 calls](write.json) · [Pixel checks](seal.json) · [Paired scores](result.json) · [Independent recount](recount.json) · [Browser checks](desk.json) · [Faster execution](../rapid-reading/)
