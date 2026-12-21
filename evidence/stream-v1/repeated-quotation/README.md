# Several questions about the same print

[Mathematics](geometry.md) · [Matched trial](protocol.md) · [Earlier bilingual examples](../quote-or-silence/desk.md) · [Reading network](../evidence-geometry/README.md)

A document has two lives in the reader. It is a sequence of visible marks from which the answer can be cut. It is also evidence about which marks in a question match a passage. Keeping those two kinds of information distinct lets the reader return a useful piece of the page even when it misreads a character.

The smaller calculation gave **all 64 original replies** and took **15.04 seconds** in total on one Intel Core i9-14900K thread. Across the same two-question jobs this was 1.76× as fast as the [rescaled reader](../optical-scale/) opening each page twice and 6.17× as fast as the earlier page cache. These are two comparisons of the same new route. They cannot be multiplied.

## Ask from a desktop CPU

This command uses the local twelve-block research checkpoint. The code, output examples and [checks of the fitted reader](../evidence-geometry/) are public. The checkpoint is absent from a fresh checkout. For a model with publicly obtainable weights see [Sightline](../shared-reader/).

```sh
python -m equisymbol.ask_print \
  --image evidence/stream-v1/quote-or-silence/desk/notice/page.png \
  --question-text 'Where will the astronomy club meet?' \
  --question-text 'What time does the lecture on binary stars start?' \
  --out astronomy
```

Inspect the first returned crop and compare the proposed letters. Each contains the model's actual output.

Original | Proposed spelling
---|---
[![Meeting room in the notice](../quote-or-silence/desk/notice/0-answer.png)](../quote-or-silence/desk/notice/0-answer.eqg) | [![Spelling of the meeting room](../quote-or-silence/desk/notice/0-spelling.png)](../quote-or-silence/desk/notice/0-spelling.eqg)
[![Time in the notice](../quote-or-silence/desk/notice/1-answer.png)](../quote-or-silence/desk/notice/1-answer.eqg) | [![Spelling of the time](../quote-or-silence/desk/notice/1-spelling.png)](../quote-or-silence/desk/notice/1-spelling.eqg)

The first answer reads Room 207 on the page and Room 2O7 in the proposed spelling. A zero has become a capital O. The second answer reads 6 pm. Select **001/answer.png** or **002/answer.png** to see the actual marks. Each folder also contains the returned stream in `.eqg`, the original and interpreted page streams, the proposed spelling and an address in the original page. The time in `index.json` for each request excludes writing files.

Reuse a page returned in a previous exchange. This example opens the mark stream that the earlier reader emitted for a Chinese notice.

```sh
python -m equisymbol.ask_print \
  --glyphs evidence/stream-v1/quote-or-silence/desk/travel/page.eqg \
  --question-text '开往海洋博物馆的班车从哪里出发？' \
  --question-text '最后一班车什么时候发车？' \
  --out shuttle
```

The same four input forms work for either side. Supply exactly one of `--image`, `--text`, `--tokens` and `--glyphs` for a page. Use any number of `--question-image`, `--question-text`, `--question-tokens` and `--question-glyphs` arguments in the desired order. The token form expects the native integer IDs as a JSON list. The image form accepts an uncropped photograph of a short printed passage. The page and each question together must fit 960 marks. Reopen a changed photograph to refresh the measurements.

## How much computation is shared?

Reader | Both questions s | First s | Second s | Ratio, both (95% limits) | Ratio, second (95% limits)
---|---:|---:|---:|---:|---:
Rescaled, reopen | 26.50 | 13.12 | 13.38 | 1.76 (1.69–1.83) | 3.53 (3.40–3.66)
Original cache | 92.88 | 88.72 | 4.16 | 6.17 (5.83–6.50) | 1.10 (1.02–1.19)
Reduced cache | 15.04 | 11.25 | 3.79 | 1 | 1

The comparison uses two questions per page. The first request includes opening the page. Selection ends when the model returns the original span. Total time also includes serialization of the original page, proposed page, quote and proposed spelling in both PNG and EQG. The intervals resample 16 articles, preserving their two questions and prints. They quantify variation across these articles on this CPU. They omit variation across processors, training runs and days.

Each of the [192 readings](recount.json) matched the corresponding output of the unscaled reader. Running [eight fresh processes](examples.json) gave 24 of 24 matching outputs on four notices. This included the unsupported proposals. The [first timing attempt](collection.md) stopped on a check of article identifiers. All times above come from the complete repeat. See the [individual timing records](readings.jsonl.gz) and [summary](result.json).

The reader proposes a span even when the requested fact is absent. The [example about the speaker](../quote-or-silence/desk.md) illustrates the problem. This replay measures file equality and running time. It gives no additional credit for the quality of an answer.
