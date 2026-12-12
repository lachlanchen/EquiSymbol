# A picture can be a word for the duration of a conversation

When the only way to identify a word was to compare **two different recordings** of a handwritten sign, the compact assistant supplied the right picture in 385 of 980 replies. The same backbone trained to refer to drawings by number gave 139 correct replies. Both systems got 980 when the question repeated its key exactly. Repetition makes identity sufficient. The hard case is recognizing the same character in a different hand.

[Protocol](design.md) · [Measurements](measure.md) · [Architecture](engine.md) · [Proofs](theory.md) · [Source roster](panel.json) · [Free replies](freeze.json) · [Scores](result.json) · [CPU verification](cpu.json)

## What goes through the model

A typed string is rendered as glyphs. Photographs and glyph streams can carry shapes outside the vocabulary. Equal input rasters share a temporary address including colour, dimensions and transparency. At the input and at each generated step, a protected symbol refers to the original pixels. Text continues through the ordinary spelling model. A soft gate and scores over visible occurrences let the decoder choose a spelling, a specific picture or the end of its answer. No answer grammar or post-generation substitution is used for the visual model.

The [selected language network](../assistant/README.md) has 79,524,480 weights. The [visual adapter](visual.json) learned 1,234,177 parameters with a frozen [264,864-parameter encoder](../atlas/fit.json). The [number control](handles.json) learned 409,600. Both saw the same 196,608 requests twice, in 6,144 updates each. On one RTX 4090 D the two runs took 452 and 434 seconds respectively after separate admission checks. The visual fit peaked at 3.64 GiB of allocated GPU memory. These costs exclude pretraining. Visual inputs took 664,599 sequence positions across the evaluation, against 888,538 for numbered handles. Computing image features has its own cost.

## What was correct

Every count requires a natural stop, a well-formed spelling and exactly the right output pixels in order. Missing stops, extra explanations and invalid spellings fail. The control with visual features removed retains positions and the same adapted weights. The unadapted model uses numbers.

| Free answer | Requests | Visual | Visual features removed | Trained numbers | Unadapted |
|---|---:|---:|---:|---:|---:|
| Eight-way matching, different hand | 980 | 385 | 114 | 139 | 0 |
| Change the question picture | 980 | 382 | 110 | 121 | 0 |
| Repeat a picture literally | 980 | 980 | 114 | 980 | 60 |
| Rotate the rows | 980 | 385 | 117 | 111 | 0 |
| One historical form by caption | 256 | 256 | 256 | 256 | 4 |
| Exchange two forms under captions | 256 | 256 | 256 | 256 | 4 |
| Two forms in the order requested | 256 | 256 | 256 | 256 | 2 |
| Reverse the requested order | 256 | 256 | 255 | 256 | 1 |
| Exchange drawings for the two-form answer | 256 | 256 | 256 | 256 | 2 |
| Replace a whole passage answer by a picture | 800 | 642 | 588 | 662 | 117 |
| Replace a letter in a passage answer | 800 | 326 | 294 | 334 | 135 |

On different hands the correct picture was returned on 187/490 English and 198/490 Chinese instructions. The visual advantage over the trained number control was 25.1 percentage points (95% interval 20.1 to 29.9, resampling the 49 [Kuzushiji](kana.json) query classes). With identical number strings for all 490 questions in each language, any deterministic rule that only sees those strings can select the correct address at most 150 times in total. The visual answer changed in 833 pairs when the question drawing changed. The original target was still returned on 93 of the exchanged questions. Both answers were right in 154 pairs.

A nearest-cosine matcher **given the key and value positions** scored 426/980. The visual writer trailed it by 4.18 points (post hoc paired interval −6.43 to −1.94). Improving the perception and use of a second recording remains worthwhile. Numbered prompts also held a small advantage on the modified [XQuAD](../exams/) reading tasks. One reference in each representation exceeded the 48-step output budget and stayed in the denominator.

All 256 modern labels in the historical exercise occurred in training charts. No original test RGBA array was repeated there. Captioned selection verifies binding, order and transport. The results leave the ability to date an unlabelled shape unresolved. The answer pictures here are **selected from the input**. Drawing new strokes is a [separate experiment](../tracing/).

## Replaying an output

The score replay checked 27,875 visual and 27,929 ablated output decisions. Computing scores in the visual field and by occurrence indexing gave the same winner every time. A separate [CPU replay](../../../research/replay_stream_interleaved.py) reconstructed every visual reply from its saved action IDs, including 7,454 selected pictures. Fresh singleton calls using portable pages and **portable questions** agreed on 26/26 action sequences, pixels and stops, one per language and intervention. Some of those replies were wrong. Checks of storage fidelity and prediction accuracy answer different questions.

For a local installation with matching checkpoints, the [writer](../../../radial/stream_mixed_writer.py) accepts a Folio or an encoded Tape in either argument. Its `write` method saves the field trace, a portable `answer.eqg`, complete PNG sheets and the original individual drawings. Removing the optional text projection leaves the images intact. Dataset and model access requirements apply separately.
