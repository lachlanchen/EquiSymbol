# What changes when the notice changes?

[Run the reading table](../../../docs/reading-table.md) · [All 16 notice replies](result.json) · [Eleven other requests, choices and packet digests](check.json) · [Edit a glyph packet in the browser](https://lachlan.lazying.art/EquiSymbol/marks.html)

> 周六要进馆还书，应该走哪个门？只写门名。

Which door should I take to return a book inside the library on Saturday? The notice assigns two different entrances for returns and reservations. It also names a third door for a drop box. We exchanged just the two entrances. The question stayed the same.

| First notice | Entrances exchanged |
|---|---|
| [![The reader replies 东门](q00/window.png)](q00/window.png) | [![The reader replies 西门](q04/window.png)](q04/window.png) |
| [Original notice](q00/notice.png) · [Answer stream](q00/answer.eqg) | [Changed notice](q04/notice.png) · [Answer stream](q04/answer.eqg) |

The reader changed **东门** (east) to **西门** (west). When asked where to collect a reservation it changed [west](q02/answer.png) to [east](q06/answer.png). All four requests ran again on [shaded JPEG print](q08/notice.png). Each of these eight readings had a partner with the original spacing. All sixteen were right. The layout decision added space on clean print and retained shaded print because the letters left insufficient clear space between lines. There was no accuracy difference on this example. See the [larger comparison](../page-rhythm/) for the uncertainty over different questions.

## One question in three forms

A ferry due at 15:10 was cancelled. The next one left at 15:45. The model gave the same [35-minute answer](times-text/answer.png) on all three inputs, including identical packet bytes.

| Input | Page shown to the user | Output |
|---|---|---|
| Printed by the reader from ordinary typing | [Browser](times-text/view.png) | [Glyphs](times-text/answer.eqg) |
| [A saved glyph stream](times-glyphs/request.eqg) | [Browser](times-glyphs/view.png) | [Glyphs](times-glyphs/answer.eqg) |
| [A degraded rendering in a different font](times-photo/request.png) | [Browser](times-photo/view.png) | [Glyphs](times-photo/answer.eqg) |

This is one easy calculation repeated three ways. An [earlier example](../open-library/browser/) gave a trip duration forty minutes too long.

## Asking for an illustration

The optional decision step compares the two orders of “use a reference” and “answer directly”. It wrote the intended choice on all eleven turns. Five turns used an illustrated dictionary. They covered three presentations of 馬, the request for 日 and a question about the origin of *telescope*. An [ordinary writing request about 馬](sentence-text/view.png), a [different request about telescope](use-text/view.png) and a [Chinese to English translation](chinese-text/view.png) got direct replies.

Asking for the oracle-bone and bronze forms of 馬 opened the 馬 entry three times. All three replies placed **bronze before oracle bone**, reversing the request. The photograph changed the wording. On 日, the reader quoted the oracle-bone and seal forms but called the second drawing clerical. On *telescope*, it returned all six fields and went beyond the displayed evidence when attributing a language to the suffix. We retain the positions and checksums of these local dictionary cells. The [public atlas example](../open-library/browser/) includes the actual reusable drawings.

## How to check

We used one RTX 4090 D, the original Qwen3-VL-8B-Instruct writer in EquiSymbol, a local research shelf and the optional `--layout --auto` settings. Inputs were written by the evaluator as demonstrations. The requests were visible to the reviewer. They provide neither a blind accuracy estimate nor independent verification of historical explanations.

We ran an ordinary Chromium client against the loopback service and downloaded the returned packets in memory. We read back every choice and reconstructed the eleven replies from their print sheets and cut positions. The notice check also read every door name directly from the reply cells. No system prompt received the answer strings. An initial attempt to collect the first notice failed after Chromium dropped the completed response from the network cache. The [replay](../../../research/page_rhythm/notices.py) reads a copy of the same response stream the page consumes. [Visitor](../../../research/page_search/visit.py) contains the eleven other requests, wrapped for module use. [Verification code](../../../research/page_search/table_check.py) checks both runs. The private asset store, full network records and dictionary images stay on the workstation.
