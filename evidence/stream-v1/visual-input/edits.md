# Does a single new mark change the answer?

[Complete check](protocol.md)

Use these four new questions with no accompanying page. Each row uses two questions with one cell changed in the visible stream. Start with the first reading. In the second request, replace the indicated rectangle in its received packet, with no access to the revised prompt text during inference. Use the prediction update as in the ordinary single-call test. Allow up to 64 output decisions including a stop. Keep the full answer, exact text credit and voluntary stop separate from a check for the changed value in context.

| First input | Change | Exact expected outputs |
|---|---|---|
| Maya left the cold samples in locker 734 and the dry ones in locker 165. Which locker contains the cold samples? Give only its number. | 3 → 8 | 734, 784 |
| Our morning train departs from platform C. The evening service leaves from platform F. Which platform do I need in the morning? Give just the letter. | C → H | C, H |
| 讲座改到周三，读书会仍在周日。讲座现在是星期几？只写“周”加一个汉字。 | 三 → 五 | 周三，周五 |
| 小林去了杭州，小何去了郑州。小林去了哪个城市？只写城市名。 | 杭 → 苏 | 杭州，苏州 |

Also read the fourth original question after changing its city-initial glyph to the first oracle-bone drawing of 水 in the local illustrated book, using its unlabelled original pixels. Require full visual routing and preservation of those pixels in the stream. Record its answer without marking that drawing as an instance of a particular modern character. No OCR or dictionary answer is supplied. No correctness claim follows from these four authored pairs.
