# Ask the same question after the destination changes

[Interface](../interface.md) · [Browser procedure](../desk.md) · [Measured evaluation](../) · [Original reader](untouched.json) · [Trained reader](predict.json)

Both the page and the question are images. In the first note Li Ming travels to Wuhan. In the second, the destinations have been exchanged. The reader’s answer changes from 武汉 to 苏州. The two question images have identical bytes. The browser downloads the model’s strokes, with a separate reading in text.

[![Original railway page with 武汉 as the written answer](predict/rail-0.png)](predict/rail-0.png)
[![The same question on the exchanged railway page, answered 苏州](predict/rail-1.png)](predict/rail-1.png)

## What was checked

The four short notes were written for the interface and were already familiar to the project. Each has two versions and two questions. These sixteen cases illustrate behavior in the browser. Use the [larger fixed comparison](../) to assess transfer.

| Browser test | Original | Prediction update |
|---|---:|---:|
| Exact short reply | 0/16 | 14/16 |
| Expected words present anywhere | 16/16 | 14/16 |
| Both short replies exact on one page | 0/8 | 6/8 |
| Stopped without reaching the limit | 16/16 | 16/16 |

The original wrote longer explanations. Its zero exact answers cannot be read as zero understanding. On the two exact misses the update wrote “baker” and “The bakery” for “the bakery”. The [first miss](predict/miss.png) and the [narrow screen](predict/narrow.png) preserve complete turns. Compare the [first original reply](untouched/rail-0.png).

The second check uploaded the first railway question and then asked the next question in the same session. The trained writer returned 武汉 and 苏州. Direct typing, automatically printed text, the token file and the EquiSymbol packet all gave 武汉 on the first question. The two models used the same frozen 2.13-billion-parameter backbone. The prediction update adds 6,225,920 trainable values. The illustrated entry reader has its own assessment.
