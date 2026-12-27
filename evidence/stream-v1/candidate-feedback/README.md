# What can a reader learn from the answers?

Letting the passage attend to one summary mark per alternative helped more on C³ than exposing every part of every alternative. The summary reader solved 1,241 questions against 1,161 with unrestricted feedback into the passage, a gain of 4.17 percentage points (paired 95% interval 1.90 to 6.38). **A reader with one shared passage can recover some of the loss from sharing.** The strongest evidence here concerns the information allowed back into the passage. The extra benefit of predicting a second printing is uncertain on C³.

[Design](protocol.md) · [Mathematics](theory.md) · [Fit](../../../research/candidate_feedback/fit.py) · [Reader](../../../equisymbol/candidate_feedback/) · [Scores](result.json) · [Independent recount](recount.json)

## What changed inside the model?

Full reads the passage again with each possible answer. Shared reads the passage once and passes the result to each option. Open lets every common location also see every alternative. Relay limits that return path to just one control mark per alternative at each layer. Predict has the Relay architecture. During training it also predicts the unrestricted reader's relative scores and hidden representations in the other typeface, with one fifth of the original passage hidden in the student's second reading.

All five use the same 85,836,590 stored numbers by count, including the eye. The three new fits update 78,364,418 in 7,395 steps on the same 19,714 images of 9,857 questions, three passes. Predict has no second reader at inference. [Open](open.json), [Relay](relay.json) and [Predict](predict.json) took 169, 161 and 376 seconds on one RTX 4090 D, with 43.6, 42.0 and 103.8 kJ measured on that board during the recorded intervals. Predict requires an existing Full teacher. All start from a PERT-derived reading model trained on pictured quotations. Prior pretraining exposure is unknown.

## Getting the ink right twice

Each entry counts correct original answer strips in **both** fonts. No returned alternative is transcribed and rewritten for credit.

| Collection | Questions | Full | Shared | Open | Relay | Predict |
|---|---:|---:|---:|---:|---:|---:|
| C³ dialogue | 814 | 536 | 489 | 485 | 514 | 545 |
| C³ mixed | 1,103 | 749 | 692 | 676 | 727 | 720 |
| C³ development | 1,917 | 1,285 | 1,181 | 1,161 | 1,241 | 1,265 |
| LogiQA 2.0 Chinese development | 1,569 | 394 | 412 | 411 | 391 | 451 |

On C³, Predict gained 84 over Shared, or 4.38 percentage points (2.19 to 6.59). It gained 24 over Relay (−0.78 to 3.30 points) and lost 20 to Full (−3.21 to 1.13 points). The last lower endpoint missed the registered −3 point threshold. Reversing the answer panels changed 4 of 3,828 completed decisions, leaving 99.896% agreement, just below 99.9%. Hiding the passage, hiding the question or removing feedback reduced Predict to 679, 942 or 1,124. There were no score ties. Six images lost a line or exceeded the width limit.

LogiQA tests transfer without training on that collection. Predict gained 60 over Relay (1.60 to 6.06 points) and 57 over Full (0.89 to 6.32), but its interval against Shared was −0.19 to 5.22. Hiding the question still left 422 complete answers, with the paired lower limit against that control at zero. Hiding the passage left 385. All 3,122 completed decisions survived reversal and 16 images lost a line. Repeating a uniform guess in both fonts has an expectation of 392.25. The best observed rate, 28.7%, is weak. Neither collection cleared all requirements. Full remains available.

The [screen](roster.json) retained 1,917 of 3,816 C³ and 1,569 of 1,593 LogiQA questions. Normalized training-question matches removed 1,307 C³ questions. The [sealed reading check](seal.json) retained the optical failures and found no incorrect original strips for the selected identities. The independent count covers 62,748 responses and 60 intervals. Intervals resample documents. They do not include variation across training seeds. The [timed panel](timing.json) on 128 C³ sheets took a median 1.645 s with Full, 1.168 with Shared, 1.104 with Open, 1.067 with Relay and 1.330 with Predict over three warm passes. Full divided by Predict gave 1.24 (1.14 to 1.30). Differences between identical inference architectures include runtime noise.

## Two questions about a key

A pupil moved a key from the outside pocket of a schoolbag to an inside coat pocket because it might rain. Asked where the key ended up, Predict pointed to the first location in the story. Asked why it moved, both readers returned the right reason. These are the two questions on this notice from the [earlier eight examples](../branch-reading/notices.json). On all eight, Full and Predict solved three each, Shared four, and Open and Relay five each.

| Original question | Relay | Predict |
|---|---|---|
| [Where was the key last?](examples/4-question.png) | ![Inside coat pocket](examples/4-relay.png) | ![Outside schoolbag pocket](examples/4-predict.png) |
| [Why move it?](examples/5-question.png) | ![Concern about rain](examples/5-relay.png) | ![Concern about rain](examples/5-predict.png) |

[All original notice pictures, replies and EQG packets](notices.zip) · [Choices and source rectangles](notices.json). The examples are public, separately written fixtures. Publisher texts, individual benchmark outputs and derived weights remain private.
