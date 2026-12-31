# One reply, two pages

During a solar eclipse the reader picked out *the Moon*. On another page it found its mean radius, 1,737 km. Inspect the eight marks that carried the first answer, including the space, or open a new question and use the same strip yourself.

[Instructions](../../../docs/glyphs.md#put-an-answer-in-another-question) · [Typed examples](eclipses.json) · [Sources and test plan](design.md) · [Separate article comparison](../answer-bridge/)

[Compare the original cells online](https://lachlan.lazying.art/EquiSymbol/reading/link.html?lang=en) · [打开中文回放](https://lachlan.lazying.art/EquiSymbol/reading/link.html?lang=zh) · [Terminal commands](../../../docs/glyphs-cli.md#carry-the-original-marks-to-a-new-page)

## Try it on the workstation

Run `ilm-link` or open **EquiSymbol Visual Reader**. Choose **English & Chinese · Read or calculate a number**. For the English solar eclipse, give it the [first page](desk/inputs/en-print-solar-first.png) and [first question](desk/inputs/en-print-solar-ask.png). Check the reply. Choose **Insert into question**. Enter `What is the mean radius of ` before the strip and ` in kilometers?` after it. Keep the spaces on each side.

[![The original marks inside a new question](desk/desktop/en-print-solar-editor.png)](desk/desktop/en-print-solar-editor.png)

Choose **Set question** and change the passage to the [second page](desk/inputs/en-print-solar-second.png). Read again. To try just this last step use the saved [question](desk/desktop/en-print-solar-question.eqg). The page gives both numbers. The only link to the first page is the strip inside the new question.

[![The second reading](desk/desktop/en-print-solar-answer.png)](desk/desktop/en-print-solar-answer.png)

## What the model answered

| Question | First reply | New strip | Final reply | Both correct |
|---|---|---|---|---|
| [English · print · lunar](desk/inputs/en-print-lunar-ask.png) | [Earth](desk/desktop/en-print-lunar-first.eqg) | [Question](desk/desktop/en-print-lunar-question.eqg) | [6371](desk/desktop/en-print-lunar-last.eqg) | Yes |
| [English · print · solar](desk/inputs/en-print-solar-ask.png) | [the Moon](desk/desktop/en-print-solar-first.eqg) | [Question](desk/desktop/en-print-solar-question.eqg) | [1737](desk/desktop/en-print-solar-last.eqg) | Yes |
| English · typed · lunar | [Earth](desk/desktop/en-type-lunar-first.eqg) | [Question](desk/desktop/en-type-lunar-question.eqg) | [6371](desk/desktop/en-type-lunar-last.eqg) | Yes |
| English · typed · solar | [the Moon](desk/desktop/en-type-solar-first.eqg) | [Question](desk/desktop/en-type-solar-question.eqg) | [1737](desk/desktop/en-type-solar-last.eqg) | Yes |
| [Chinese · print · lunar](desk/inputs/zh-print-lunar-ask.png) | [地球](desk/desktop/zh-print-lunar-first.eqg) | [Question](desk/desktop/zh-print-lunar-question.eqg) | [6371](desk/desktop/zh-print-lunar-last.eqg) | Yes |
| [Chinese · print · solar](desk/inputs/zh-print-solar-ask.png) | [月球](desk/desktop/zh-print-solar-first.eqg) | [Question](desk/desktop/zh-print-solar-question.eqg) | [1737](desk/desktop/zh-print-solar-last.eqg) | Yes |
| Chinese · typed · lunar | [地球](desk/desktop/zh-type-lunar-first.eqg) | [Question](desk/desktop/zh-type-lunar-question.eqg) | [6371](desk/desktop/zh-type-lunar-last.eqg) | Yes |
| Chinese · typed · solar | [月球](desk/desktop/zh-type-solar-first.eqg) | [Question](desk/desktop/zh-type-solar-question.eqg) | [1737](desk/desktop/zh-type-solar-last.eqg) | Yes |

All eight runs identified the body and its radius correctly. The examples were written for this demonstration. Four questions about eclipses appear once as text and once as pictures, followed by the same request for the mean radius in each language. Display text is taken from the returned marks. Each link beside a reply contains the actual EQG file.

The second page supplies both Earth’s radius and the Moon’s. Switching the first question while keeping this second page fixed changed the final reply in both languages and both input formats. In the [separate MuSiQue comparison](../answer-bridge/), the same incoming model got both steps right on 33 of 128 pictured problems. Each of those problems included an explicit place to insert the first answer. Use a source you can check.

## Marks without a name

Load the two [drawings of 樊](../reopened-answers/) as a question. Choose **Add words around this strip**. Put 比较 on the left and 的写法。 on the right. The [saved question](desk/desktop/two-forms.eqg) preserves the third and fourth marks as the original pictures. This checks survival of the drawings. No model gets credit here for interpreting either historical form.

[![The two original drawings inside a question](desk/desktop/two-forms-question.png)](desk/desktop/two-forms.png)

A separate [independent installation](independent.md) contains the native terminal reader. Its answer network and visual front ends retain 28,981,024 parameter entries, including the derived filters used to speed up the line camera. The installed program requires no training collection to answer new questions.

## What was checked

The [browser test](desk/result.json) ran on a desktop and in a narrow touch viewport on the same workstation. Both used the same trained reader. It submitted 8 new questions per viewport and repeated each one from its saved file. 8 returned a second answer. Every repeated response matched, including the decision to answer. The client also rejected a 257-mark question and cleared a cancelled edit. [Open the narrow view](desk/phone/en-print-solar-editor.png).

A [fresh Python process](desk/api.json) repeated all eight cases and checked the replies against the downloads. Restore took 4.14 s. The eight cases, including reading the second pages again, took 4.24 s after restore on one CPU core. [Python example](../../../docs/glyphs-cli.md#carry-the-original-marks-to-a-new-page) · [Replay](../../../research/question_desk/replay.py) · [Browser check](../../../research/question_desk/browser.py)

The [terminal check](desk/command.json) starts a fresh process on each solar question. Typed English, English in print, typed Chinese and Chinese in print all reproduced the browser’s decisions and answer files. Reopening the saved English reply reproduced the second question. A request to overwrite an existing folder left every file intact.

## 在本机试读

运行 `ilm-link`，选择「中英文 · 查找或计算数值」。把[日食原文](desk/inputs/zh-print-solar-first.png)和[问题](desk/inputs/zh-print-solar-ask.png)分别交给阅读器。先核对原图，再选「插入新问题」。在字形之前输入「请问」，之后输入「的平均半径是多少千米？」。选择「设为问题」，把原文换成[第二页](desk/inputs/zh-print-solar-second.png)。这个步骤只把回答的字形放进新问题。如果第一步答错，第二步也可能跟着答错。
