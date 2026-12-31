# The same strip in two readers

Run `ilm-follow` on the training workstation to try the second reader on English pages. Close the other reader first. The two share one address. [Try the original eclipse example](../) with the same questions, pages and spaces on both sides of the answer. [English and Chinese examples](../eclipses.json) · [Sources](../design.md)

[![The second reader follows the Moon to its mean radius](desktop/en-print-solar-answer.png)](desktop/en-print-solar-answer.png)

## What changed

The usual bilingual reader, `ilm-link`, answered both questions in all eight demonstrations. With the adapted reader, the typed Chinese lunar question produced a literal zero. The second question then contained this zero and the reader gave the difference between the two radii. The same question in print returned 地球 and then 6371. Inspect the [typed insertion](desktop/zh-type-lunar-question.png) and the [pictured insertion](phone/zh-print-lunar-editor.png).

| Example | First reply | Question with this reply | Next reply | Both right |
|---|---|---|---|---|
| en · picture · lunar | [Earth](desktop/en-print-lunar-first.png) | [PNG](desktop/en-print-lunar-question.png) · [EQG](desktop/en-print-lunar-question.eqg) | [6371](desktop/en-print-lunar-last.png) | Yes |
| en · picture · solar | [the Moon](desktop/en-print-solar-first.png) | [PNG](desktop/en-print-solar-question.png) · [EQG](desktop/en-print-solar-question.eqg) | [1737](desktop/en-print-solar-last.png) | Yes |
| en · typed · lunar | [Earth](desktop/en-type-lunar-first.png) | [PNG](desktop/en-type-lunar-question.png) · [EQG](desktop/en-type-lunar-question.eqg) | [6371](desktop/en-type-lunar-last.png) | Yes |
| en · typed · solar | [the Moon](desktop/en-type-solar-first.png) | [PNG](desktop/en-type-solar-question.png) · [EQG](desktop/en-type-solar-question.eqg) | [1737](desktop/en-type-solar-last.png) | Yes |
| zh · picture · lunar | [地球](desktop/zh-print-lunar-first.png) | [PNG](desktop/zh-print-lunar-question.png) · [EQG](desktop/zh-print-lunar-question.eqg) | [6371](desktop/zh-print-lunar-last.png) | Yes |
| zh · picture · solar | [月球](desktop/zh-print-solar-first.png) | [PNG](desktop/zh-print-solar-question.png) · [EQG](desktop/zh-print-solar-question.eqg) | [1737](desktop/zh-print-solar-last.png) | Yes |
| zh · typed · lunar | [0](desktop/zh-type-lunar-first.png) | [PNG](desktop/zh-type-lunar-question.png) · [EQG](desktop/zh-type-lunar-question.eqg) | [4634](desktop/zh-type-lunar-last.png) | No |
| zh · typed · solar | [月球](desktop/zh-type-solar-first.png) | [PNG](desktop/zh-type-solar-question.png) · [EQG](desktop/zh-type-solar-question.eqg) | [1737](desktop/zh-type-solar-last.png) | Yes |

Each row gives an authored example. The screenshots and packets came from the local application. Desktop and phone-sized browser windows agreed on the replies. Each saved question gave the same second reply on reopening, including the wrong answer. Two [historical drawings](phone/two-forms.png) also survived a save and reload in both windows. [Original packets and measurements](result.json)

## Check on separate passages

The [English comparison](../../retained-actions/) used 92 separate MuSiQue problems in two forms. The application repeated all 546 recorded requests, including refusals, and 178 transfers. On six first questions the reader declined to answer, so the second question could not be assembled. Each form used all 92 original questions for a separate direct reading. The local model took 4.07 s to load. A warm request took a median 363 ms and a 95th percentile of 1.20 s on one CPU core. [Application checks](../../retained-actions/application.json) · [Replay plan](../../retained-actions/application.md)
