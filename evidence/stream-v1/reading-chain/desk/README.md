# Two questions in Chinese print

On this workstation run `ilm-styles` and select **Research only · Chinese · Printed styles**. The browser runs locally and uses the CPU. The ordinary reader remains available in the same menu.

[![An answer from the pictured passage and question](desktop/kai/first-screen.png)](desktop/kai/first-screen.png)

1. Load the [UKai passage](desktop/kai/page.png) and the [first pictured question](desktop/kai/first.png). The reader answered [七点](desktop/kai/first/answer.png), seven o'clock.
2. Keep the page, include the preceding question and replace the current question with the [second picture](desktop/kai/second.png). It selected [中文](desktop/kai/second/answer.png), Chinese.
3. Choose **Use as passage**, or download [the second answer](desktop/kai/second/answer.eqg) and load it as the passage. Enter 这一页写了什么？ The two returned marks [survived the new reading](desktop/kai/again/answer.eqg) byte for byte.

The source is a paragraph in the [Chinese project introduction](../../../../i18n/README.zh-Hans.md). This demonstration checks what crossed the interface. All three print styles gave the same two quoted answers at desktop and phone widths. The browser downloaded each answer in EQG and PNG. The follow-up used the second answer packet as its complete page, with the old question cleared. The phone check used a narrow browser viewport on the same machine. Compare the [phone view](../desk/phone/basic/second-screen.png).

## What the tests establish

Across [1,152 requests](../application.json) the local interface reproduced the saved decisions, including mistakes. The median request took 318 ms after a 5.07 s restore. The 95th percentile was 609 ms. These costs include the source response. For the [browser check](result.json) both display sizes repeated ten archived requests and nine public actions each. The archived passages remain local.

Most questions in unfamiliar print still failed. Only **85 of 512** pictured questions in the [larger comparison](../README.md) received exact answers. Inspect the original pixels and the selected range before relying on a reading. These pages use fonts. They provide no accuracy estimate on original handwriting or photographs.

[Predeclared checks](../application.md) · [Application replay](../../../../research/style_camera/replay.py) · [Browser replay](../../../../research/style_camera/browser.py)
