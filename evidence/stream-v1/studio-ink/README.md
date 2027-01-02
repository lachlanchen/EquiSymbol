# Reading and reusing a model reply

[Use the application](../../../docs/glyph-studio.md) · [Plan](protocol.md) · [Model and browser checks](trial.json) · [Command-line runs](commands.json) · [Installation check](../studio-port/)

One local model read a two-column image and answered “north gate” in ten marks, including a space. We could inspect the corresponding picture, pick it up as a new passage and save the model's own answer. Its ten proposed marks reappeared unchanged in a new request. The application retains both the [real cut](examples/sample-citation.eqr) and the [written strip](examples/sample-answer.eqr).

[![Original two-column picture, question, reply and location](examples/desktop-page.png)](examples/desktop-page.png)

[Original page stream](examples/sample-source.eqr) · [Question](examples/sample-question.eqr) · [Written answer](examples/sample-answer.eqr) · [Source cut](examples/sample-citation.eqr) · [Phone layout](examples/phone-page.png)

## Where the answer went

The two tracks of a strip retain the reader's proposed glyphs and the original observations. A written answer has two identical tracks. A source quotation may have different tracks. In Chromium 148.0.7778.96 at 1360 × 955 and 390 × 846, we ran the two-column notice, downloaded both outputs, selected its cited range on the input and reopened the selected glyphs. We then gave the writer's reply back as a file. Both modes returned the saved bytes. The downloaded files agreed across both displays. There were 20 local browser requests, no external requests and no reported page errors. The phone layout uses a narrow desktop viewport.

We checked 60 recorded fields from the typed notice, native identifiers, one- and two-track streams, mixed inputs, a refusal, a translation and six pictures with accented letters. All 60 were byte-identical and agreed after lossless decoding. Switching back from translation restored the page reader and its original answer. The first two questions in two printings of the [stroke camera](../unified-ink/) study matched the stored readings and outcomes. No confidential source or answer from that study appears here.

An initial replay stopped when the test compared a Python pair of offsets with the JSON array representing it. We serialised the live offsets to the same format and repeated the test. The source and answer pixels, model choices and prior files were unchanged.

## A name is optional

The notice assigns one seal to the north gate and the other to the south gate. We asked which seal belonged at each gate, reversed the two pictures in the notice and asked both questions again. The model returned the requested sign in all four cases. It followed the same sequence of addresses and changed the pixels. The question labels, layouts and reversal are part of the check. The writer received no address hint.

| Question | Input order | Answer marks | Local positions returned | Exact | Stop |
|---|---|---:|---|---|---|
| north | Original | 1 | 1 | Yes | eos |
| north | Reversed | 1 | 1 | Yes | eos |
| south | Original | 1 | 2 | Yes | eos |
| south | Reversed | 1 | 2 | Yes | eos |

We numbered distinct local shapes from one in order of first appearance. In each version the address of the requested shape depends on its position in the sentence. This check uses an authored question with the [original drawings](../local-glyphs/). The two public domain images of 樊 come from Wikimedia Commons, labelled [bronze](https://commons.wikimedia.org/wiki/File:%E6%A8%8A-bronze.svg) and [seal](https://commons.wikimedia.org/wiki/File:%E6%A8%8A-seal.svg). See the [source inventory](../point-and-read/examples.json) and [pixel addresses](../local-glyphs/extension.json). North and south are arbitrary labels in the example. This check tests consistency when a drawing changes. The [larger score comparison](../open-quote/) tests whether the temporary addresses help answer real questions.

[![Two unlisted glyphs in one passage](examples/desktop-unlisted.png)](examples/desktop-unlisted.png)

We repeated the comparison with an Egyptian hieroglyph and a cuneiform character entered at the keyboard. The same choices returned the corresponding drawings. Six separate typed strings including repeated spaces, accented letters, punctuation and historical signs were reopened from native identifiers and both stream formats. The [typed example](examples/desktop-typed.png) is available as a [packet](examples/typed.eqr) and a [visible strip](examples/typed.png).

## Costs and limits

Restoring the 4B body took 38.07 s on an RTX 4090 D. The complete session with both browser layouts and verification took 63.3 s. Peak allocated device memory was 9.59 GiB. The job used one CPU, 9.64 GiB peak host memory and zero swap. The GPU board counter increased by 1.57 Wh.

The ordinary launcher was then run in separate processes for a typed question (42.81 s), reading its answer back (4.49 s), the two-column page (29.90 s) and the typed historical signs (22.69 s). Each writing call includes a new model load. The first attempt was interrupted while reopening the first answer. These results come from the complete repeat.

These are functional checks on reused questions and selected illustrations. They say how the application handles its inputs and returns a result. For accuracy on held material, see the [Chinese and English passage test](../answer-runs/), the [optical script comparison](../full-script/), the [phrase translation test](../phrase-ink/) and [transfer to additional letters](../letter-parts/). The reader can omit the answer, overextend it or pick the wrong place even when it writes legible glyphs. A locally assigned index gives the writer no information about a drawing's history or meaning.
