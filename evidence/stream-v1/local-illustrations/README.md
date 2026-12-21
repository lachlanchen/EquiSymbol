# Read a question and return the original drawings

[Install on a CPU](usage.md) · [Where the model succeeds and fails](../visible-subject/) · [Compare three ways to serve it](protocol.md) · [All picture credits](examples/readings.json)

Type `Show me the historical forms of 水 from the earliest to the latest.` into the browser and choose **Find forms**. The local reader locates the subject in the printed question, compares it with a library of letter shapes, reads the labels in the book and returns its drawings. Each one remains an image. The answer can enter another visual question without a transcription. The general language route is optional.

[![Local model returning three forms of water](examples/water/type.png)](examples/water/type/answer.eqg)

The drawing at the left is the one selected for the oracle bone stage. Follow the **Original** links to the individual Wikimedia Commons records. These plates illustrate selected writings. They cannot by themselves establish descent or the date of an inscription.

## Read a complete question from an image

[![Pictured question about the sun](examples/sun/reverse/question.png)](examples/sun/reverse.png)

The Chinese question asks for later examples first. Choose **Open a question**, select [the file](examples/sun/reverse/question.png) and request the drawings. Compare the order with the answer to the typed question.

Typed English, earlier first | Chinese image, later first
---|---
[![Water from early to late](examples/water/type/answer.png)](examples/water/type.png) | [![Water from late to early](examples/water/reverse/answer.png)](examples/water/reverse.png)
[![Sun from early to late](examples/sun/type/answer.png)](examples/sun/type.png) | [![Sun from late to early](examples/sun/reverse/answer.png)](examples/sun/reverse.png)

The Chinese inputs are renderings with simulated camera distortion. Select an answer above to inspect the original screen. [The water question](examples/water/type/question/glyphs.eqg) and [the ordered sun answer](examples/sun/reverse/answer.eqg) can be opened directly as glyph streams. On a phone, tap **打开问题或字形流** to supply the original picture. Choose **查字形演变**. Check **核对原文与决策过程** before trusting an unfamiliar character.

## What was checked

These two characters have been studied before. On the public edition, both models returned all rows in the requested order in both languages for both characters. The smaller research edition lacks 水. In that edition both models read the name and returned no drawings. The browser checks covered three editions, two subjects, two orders and two models. They compared displayed crops, links, downloaded glyphs and reuse against the command-line results. The typed request was also replayed from its tokens, glyphs and rendered pixels. [Browser records](desk.json) · [Clean installation](install.json)

The isolated installation used 301 tracked files (66,443,537 bytes) plus installed packages and fonts. From an empty index it built 39,144,878 bytes of type specimens and completed the first request in 29.8 seconds on one CPU thread. All four public replays agreed with the original CLI results. The desktop and mobile checks use the browser's connection state even when the small screen hides the indicator. The image replay checks the original input file separately from the screenshot.

The local reader needs 5,746,046 trained parameters, the type index and an illustrated book. It has no large model to fall back on. On 512 other requests with available entries it completed 213. Of 512 requests with unavailable entries it still supplied a wrong page 122 times. The language-assisted reader completed 275 and showed a wrong page on 123 missing requests. Both had more trouble reading the subject in Chinese. [All seven comparisons](../visible-subject/) include a stronger earlier model, which completed 353 requests. The released examples are demonstrations of an experimental reader.

## 在自己的电脑上试

[按说明安装](usage.md)后运行 `python -m equisymbol.read_illustrated --serve`，在浏览器打开终端显示的本机地址。可以直接打字，也可以打开一张完整的问题图片。例如「日字的写法发生过什么变化？请从晚到早排列。」读完后可以保存字形流，或把回答作为下一次输入。请核对识别出的字头、原图和次序。若这本书没有收录该字，仍有可能显示别的字的图。这里只列出书中的例字，不能据此断定完整的演变关系。

The public drawings are reproduced under their individual public-domain or CC0 terms. [Source index](../ancient/chronicle/sources.md) · [Per-answer sources and digests](examples/readings.json) · [Independent recount](recount.json)
