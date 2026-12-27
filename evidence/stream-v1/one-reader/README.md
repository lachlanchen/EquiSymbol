# One model in two tabs

[Installation and controls](../../../docs/one-reader.md) · [Isolated install](installation.json) · [Local course](../local-lessons/) · [Two-tab record](browser.json) · [Default record](default.json)

One copy of Qwen3-VL-8B-Instruct served the whole browser. A local course, a pictured book, the printed question reader and an experimental writing alphabet were open together. The [browser test](../../../research/verify_serve.py) kept separate tabs for two readers and alternated their turns. All nine responses stopped naturally.

- The course answered **77** on the displayed article and wrote **七十七** on the follow-up. After the tab changed to Original and back, the local edition returned the original glyph bytes. Without a page it translated the meeting time into Chinese.
- In the other tab the two printed questions got the same answer, **西门**. The first was wrong. Book search selected the article as page two among three and the reader gave **77**. The Page writing alphabet returned the bronze drawing and then the oracle-bone drawing of 馬. Their pixel hashes in order begin `e974f590` and `b7f06805`. The [request in reverse order](../named-drawings/browser/horse/) shows both sources.
- A fresh launch with the ordinary options gave **西门** again, including when the reader received the saved passage glyphs. Asked to read the answer itself, it wrote **West Gate**. It wrote **20:40** on the timetable question and **77** on the article. All six saved streams passed the display check.

These are repeated interface examples. They can show a change in a shared model or a broken glyph exchange. They do not estimate general accuracy. The book was a small, deliberately assembled directory. The Page alphabet is an optional research setting and the private research shelf is separate from the public atlas. The [public workbench check](../named-drawings/installation.json) adds the named forms and high resolution reading controls to the base installation.
