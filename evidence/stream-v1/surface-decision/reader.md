# Return a region of the photograph as an answer

This is an experimental CPU interface for pictured text. Ask where a word, name or number is visible. The reader returns one region in the original colour and resolution. The output can contain unfamiliar lettering, punctuation and more than one character. Look at the marked copy of the page to check the choice. You can ask the question in ordinary text without sending a second picture.

```sh
git sparse-checkout set --no-cone --stdin < surface-files.txt
python -m equisymbol.read_surface --page sign.jpg --text "What is the street name?" --out answer
```

Use the sparse list only in a new checkout. In a complete checkout run just the second command. Install the [reader dependencies](../../../requirements-reader.txt) in a separate environment. Use a new output directory each time. `answer.png` and `answer.eqg` contain the same selected pixels. `marked.png` places an outline over a copy. The private JSON record in `reply.json` contains the crop boundaries and digest, the strongest individual site and the support for the returned region. The right and bottom edges are excluded. Coordinates refer to stored pixels before any EXIF display rotation.

* Replace `--text` with `--image line.png`, `--glyphs question.eqg` or `--tokens ids.json`. Tokens are a JSON array of native content IDs. An input picture of the question should show one line. Use `--page` for the photograph itself. The page can instead be supplied with `--page-glyph` or `--page-text`.
* To locate an existing visual reply, give it as `--answer-glyphs`. The reader sees the written shapes. It cannot inspect whether the spelling is correct. It gives the same answer for an empty strip as for a question on its own.
* For repeated requests, keep one loaded `Reader` and use `reader.open(photo_bytes).ask(question)`. The opened page retains its visual features. A returned `Response.answer` is a Folio with a single, unlabelled image cell. No system codepoint needs to represent it.

## What changes

The [network](../conditional-ink/) emits a field of question-dependent site weights and a region per site. Its original decoder selects the peak. The [new action](../../../equisymbol/visual_dialogue/surface_decision.py) gives credit to all plausible locations consistent with each candidate. It returns a rectangle supported by the largest total mass under the [published comparison](protocol.md). Two distinct locations can support the same action, and even a site with almost no posterior probability can be the best answer. We retain all sites and their coordinates. Individual probabilities and support are internal model quantities. They do not tell a reader how often the words inside are correct.

The pure NumPy implementation discards an action only when its current support plus *all* remaining probability cannot beat the best existing lower bound, including tie priority. It visits printed regions in blocks and stores a linear amount of working memory. The separately timed C++ experiment accumulates losses with one action at a time. A second C++ implementation enumerates neighbours using the necessary centre condition and a convex hull area identity. We use this second calculation to check every issued region. The public CPU command needs no C++ compilation and the timings for the native kernels apply only to the measured search.

[Decision theory and formal verification](theory.md) · [Evaluation code](../../../research/surface_decision/) · [Question reader](../conditional-ink/) · [Previous optical checks](../visual-competition/)
