# A page, a question and a strip of evidence

[Four notices and twelve questions](desk-questions.json) · [All replies](desk/results.json) · [Reader](../../../equisymbol/read_quote.py) · [Larger evaluation of this reader](../evidence-geometry/development.md)

![Notice about an astronomy club meeting, a workshop and a lecture](desk/notice/page.png)

![Where will the astronomy club meet?](desk/notice/question.png)

| Selection from the print | Proposed spelling |
| --- | --- |
| ![Room 207](desk/notice/0-answer.png) | ![Room 2O7](desk/notice/0-spelling.png) |

The reader selected the room number and confused a zero with the letter O. The [original marks](desk/notice/0-answer.eqg) retain the digit. The [proposed marks](desk/notice/0-spelling.eqg) carry the transcription. Each stream can be opened independently.

The same model can answer a second question on this page. What time does the lecture on binary stars start?

![6 pm](desk/notice/1-answer.png)

## What is on the page?

These are authored examples, fixed [before the demonstration](https://github.com/lachlanchen/EquiSymbol/commit/7fb258c64f1e4762d9d2e12d926c9d92c7fbce7b). The reader proposes a quote even if the page is silent. Each row gives the first two answers from an image and the last, unsupported, proposal.

| Page | First answer | Second answer | Missing detail | Wrong proposal |
| --- | --- | --- | --- | --- |
| [Club meeting](desk/notice/page.png) | [Room 2O7](desk/notice/0-answer.png) | [6 pm](desk/notice/1-answer.png) | Speaker | [binary stars](desk/notice/2-answer.png) |
| [Lab notebook](desk/notebook/page.png) | [vinegar](desk/notebook/0-answer.png) | [Audrey](desk/notebook/1-answer.png) | Number of students | [three](desk/notebook/2-answer.png) |
| [班车](desk/travel/page.png) | [北门](desk/travel/0-answer.png) | [下午五点](desk/travel/1-answer.png) | 票价 | [第一班车早上八点发车，最后一班车下午五点发车。](desk/travel/2-answer.png) |
| [汉字演变展览](desk/reading/page.png) | [张老师](desk/reading/0-answer.png) | [二楼阅览室](desk/reading/1-answer.png) | 建馆年份 | [九月二十日](desk/reading/2-answer.png) |

From an ordinary print, a smaller JPEG scaled back to the same size, or separate pictures of the question and the page, Deep located all eight answers and spelled seven exactly on each route. From typed pages, byte-token runs or the initial pictured streams it spelled eight and returned identical output files across those three routes. Every route proposed a quote on the four unsupported questions. All six views use the same twelve questions. These demonstrations illustrate how to inspect a reply. The [controlled study](protocol.md) addresses the problem of unsupported questions.

## Reproduce a selection

The examples and their [measurement](../../../research/quote_or_silence/desk.py) use the fixed 31,165,916-entry Deep reader and its optical front end. The [experiment](../evidence-geometry/protocol.md) keeps that model's weights local. These commands require its verified training directory. The [public reader](../../../READING.md) uses different weights.

Run from the EquiSymbol root. The destination must be new.

```bash
p=evidence/stream-v1/quote-or-silence/desk
python -m equisymbol.read_quote --image "$p/notice/page.png" \
    --question-image "$p/notice/question.png" --out room
python -m equisymbol.read_quote --glyphs "$p/reading/page.eqg" \
    --question-text '谁负责讲解甲骨文？' --out exhibition
python -m equisymbol.read_quote --image "$p/notebook/page.png" \
    --question-text 'What did the white flask contain?' --out laboratory
```

Supply exactly one input per side. The page accepts `--text`, `--image`, `--glyphs` or `--tokens` with a JSON list of native indices. Prefix the same choices with `--question-` on the question side. The question and page must fit 960 detected positions and the answer can occupy up to 96. The CLI writes the original and working streams, the proposed quote and spelling, and a JSON receipt. Intervals count marks from zero and exclude the right endpoint. A missing spelling has a list of unidentified positions. A withheld reply from the optional calibrated branch has neither an answer packet nor an interval.
