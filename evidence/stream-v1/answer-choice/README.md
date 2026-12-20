# Which answer did the reader ask for?

A question arrives as a picture. The reader can write a reply, quote original marks, or compose a transcription with or without drawings. The [automatic choice](method.md) learns those three actions with 4,098 coefficients on the shared visual model. Dropping a common score removes one third of the coefficients in this decision. The image encoder and language model still run.

The [evaluation](result.json) covers 2,395 requests in each of two print conditions. The selector recovered 2,372 actions in the original print and 2,374 after changes in print. The harder check asks whether all three instructions about a **new subject** would work. In [24 additional triples](transfer.tsv), ordinary typesetting gave 63 correct actions out of 72 but only 15 intact triples. Changed print and uploaded images each gave 65 actions and 17 intact triples. The [minimum](protocol.md) was 16 triples in every view. The automatic selector remains optional.

## What the browser actually returned

The [36 requests](browser.json) in the [walkthrough](desk.md) chose the intended action 36 times. They had different outcomes.

* In the [16 note examples](notes/index.json) the unadapted Qwen3-VL-2B writer explained its answers. None matched the required short answer exactly. An inspection found the requested fact in all 16 explanations. These are repeated, authored probes and the inspection is unblinded. The selector uses the question image. The writer sees the page and question. The application saves the reply as a glyph stream and a PNG.
* Two of eight dictionary requests returned the required complete contents, the composition requests for 水 and 地. Two requests for quotations yielded no packet. The other four requests for explanations have no semantic grade. Three reached their output limit.
* Seven of eight book-plate answers matched the explicit operation's packet and stop. Matching another reader does not establish correctness.

Median time from submission through display was 539 ms across the mixed walk, with a median of 47 ms for the decision itself. These are separate medians on a local RTX 4090.

### Same photographed question, exchanged destinations

| Input | Full browser answer | Download |
| --- | --- | --- |
| [First page](notes/note-train-0-0/page.png) | [Wuhan](notes/note-train-0-0/browser.png) | [Output pixels](notes/note-train-0-0/answer.png) · [Stream](notes/note-train-0-0/answer.eqg) |
| [Changed page](notes/note-train-1-0/page.png) | [Suzhou](notes/note-train-1-0/browser.png) | [Output pixels](notes/note-train-1-0/answer.png) · [Stream](notes/note-train-1-0/answer.eqg) |

The [replay](../../../research/answer_choice/notes.py) checks source bytes, the photographed question, the downloaded stream, and every answer image against the browser record. The model generated the prose. The typography comes from the application's glyph renderer.
