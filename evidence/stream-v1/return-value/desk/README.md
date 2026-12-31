# Three questions about one report

Launch **EquiSymbol Visual Reader** or run `ilm-reader` on the workstation. Choose **English & Chinese · Read or calculate a number**. It runs on the CPU. Each field accepts text, a stream of marks or a picture.

[![The model chose two numbers in a Chinese report and returned 43](desktop/zh-pictured-6-screen.png)](desktop/zh-pictured-6-screen.png)

Open the [report](../../retained-answers/example/zh/page.png) in **Passage**. Load one question at a time and keep the original page. Select **Read and answer** and look at the green ranges in **Inspect marks**.

| Pictured question | Operation the reader chose | Answer pixels | Downloadable marks |
|---|---|---|---|
| [First amount](../../retained-answers/example/zh/q3.png) | Read | [109](desktop/zh-pictured-3.png) | [109.eqg](desktop/zh-pictured-3.eqg) |
| [Second amount](../../retained-answers/example/zh/q4.png) | Read | [66](desktop/zh-pictured-4.png) | [66.eqg](desktop/zh-pictured-4.eqg) |
| [How much less?](../../retained-answers/example/zh/q6.png) | Absolute difference | [43](desktop/zh-pictured-6.png) | [43.eqg](desktop/zh-pictured-6.eqg) |

The network selects the operands and operation from the page for each question. A calculator executes the chosen operation. It can calculate the wrong difference correctly if the reader chose the wrong amounts. In this case both amounts and the difference match the report. The [full example](../#same-reader-previous-questions) includes a missed year and an answer with an extra unit.

Select **Use as passage** after the last question. Ask 页面上的数字是什么？ The new page contained the complete saved 43 stream byte for byte. No earlier question went into this request. [Phone-width example](phone/zh-pictured-3-screen.png) · [English report](../../retained-answers/example/en/page.png) · [English output for the difference](desktop/en-pictured-6.png)

## Software tests and scope

The [application](../application.json) reproduced the recorded choices and answers for all 1,194 requests, including errors. Of these, 1,152 used three groups of Chinese question pairs and 42 used the earlier report. Model restoration took 5.17 seconds. Median warm request time was 90 ms, with the 95th percentile at 157 ms.

The [browser test](result.json) ran six private comparison cases, eighteen public questions across languages and input forms, and one reuse per viewport. Desktop and narrow-screen views used the same computer. For each public question the browser saved actual PNG and EQG bytes. Identical downloads are stored once. The controls and free answers come from earlier work. These counts measure delivery and reproducibility. See the [training and accuracy comparison](../) for the held questions and the limits of generalisation.

[Protocol](../application.md) · [Application test](../../../../research/number_desk/replay.py) · [Browser test](../../../../research/number_desk/browser.py)
