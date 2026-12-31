# Read the marks around a difficult character

The words immediately before and after a mark can help the reader recognise it. In this example it located 七点 and 中文 in the same paragraph across three printed styles. On 904 questions about stories it gave 142 exact answers. The improvement over 127 with only preceding context leaves most requests unsolved.

Run `ilm-link` and choose **Chinese · Read both sides of a mark** in the research section. Load the [pictured paragraph](desktop/kai/page.png) with the [time question](desktop/kai/first.png). Read and inspect the answer on the image. Then keep the page, attach the [language question](desktop/kai/second.png) and ask again.

[![The pictured paragraph, first question and model reply](desktop/kai/first-screen.png)](desktop/kai/first-screen.png)

The page is a [Chinese account of an earlier reading](../../../../i18n/README.zh-Hans.md). The first question asks for the time the model read. The second asks which language it used to translate the last departure time. Click an answer to see its reading in full.

| Print | Time | Language |
|---|---|---|
| [Reference](desktop/basic/page.png) | [七点](desktop/basic/first-screen.png) | [中文](desktop/basic/second-screen.png) |
| [UKai](desktop/kai/page.png) | [七点](desktop/kai/first-screen.png) | [中文](desktop/kai/second-screen.png) |
| [Long Cang](desktop/long/page.png) | [七点](desktop/long/first-screen.png) | [中文](desktop/long/second-screen.png) |

After the second answer, choose **Use as passage**. In every print style, the complete EQG download served as a new page with the earlier question cleared. The [narrow view](phone/basic/second-screen.png) used a phone viewport on the same machine.

在本机选择「中文 · 结合前后字形」，分别上传原文和问题。对照原图检查时间和语言。第二次回答后，可以把整段字形交给阅读器，问「这一页写了什么？」。

## Where the method fails

The questions above check delivery on one paragraph. Across [904 pictured questions](../) on stories the reader answered 121 of 452 in UKai and 21 of 452 in Long Cang. These are digital fonts. Names and numbers are particularly important to check on the original print.

The [local application](../application.json) reproduced all 1,096 recorded responses, including incorrect ones. These included the 904 story questions and 192 earlier questions. It used one CPU core. Loading took 5.22 s. After loading, a complete request took 359 ms at the median and 621 ms at the 95th percentile. The [browser check](result.json) replayed four private readings and nine public actions per viewport. Both repeated each question on the same machine. No archived story appears here.

[Checks chosen in advance](../application.md) · [Application test](../../../../research/side_desk/replay.py) · [Browser test](../../../../research/side_desk/browser.py)
