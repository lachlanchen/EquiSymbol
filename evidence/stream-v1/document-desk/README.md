# When the room on the notice changes

[Open the desk on the workstation](../../../docs/document-reader.md) · [Desktop](gpu/desktop.png) · [手机界面](gpu/mobile.png) · [Full test inputs](sources/) · [Protocol](protocol.md)

The lettering workshop moved from 青竹厅 to 松风厅. The room, time and instructor all changed. We gave the reader the [original notice](sources/notice.png) and the [revision](sources/edit.png) as complete images and asked the same three questions. Both writing modes changed all three answers correctly. The smaller reader alone recognized the time, then selected unrelated marks for the room and too much of the table for the instructor.

| Question | Before | After | Inspect the second reply |
|---|---|---|---|
| 字形设计课几点开始？ | 14:20 | 16:45 | [Original marks](gpu/edit-0/answer.png) · [New writing](gpu/edit-0/wide-written.png) |
| 字形设计课在哪个厅上课？ | 青竹厅 | 松风厅 | [Original marks](gpu/edit-1/answer.png) · [New writing](gpu/edit-1/guided-written.png) |
| 谁教字形设计课？ | 林乔 | 孙岩 | [Original marks](gpu/edit-2/answer.png) · [New writing](gpu/edit-2/guided-written.png) |

### What the model saw

[The first question](gpu/notice-0/question.png) reached the reader as marks. The compact model scored positions on the [original image](sources/notice.png), [selected five](gpu/notice-0/selection.png) and returned the actual pixels for 14:20. The local Qwen3-VL-8B writer with the Ink adapter saw either [the whole page](gpu/notice-0/wide-view.png) or [regions chosen by the compact reader](gpu/notice-0/guided-view.png). It wrote its own [visible answer](gpu/notice-0/wide-written.png). The [glyph stream](gpu/notice-0/wide-written.eqg), [source stream](gpu/notice-0/source.eqg) and [record](gpu/notice-0/reading.json) are available separately. A mark aligned after generation is a possible source, without a guarantee that the writer used that location.

| Stopped exact matches | Two notices | Changed fields correct both times | [Earlier article](sources/article.png) |
|---|---:|---:|---:|
| Compact reader on CPU | 2/6 | 1/3 | 0/3 |
| Compact reader on GPU | 2/6 | 1/3 | 0/3 |
| Selected regions and writer | 6/6 | 3/3 | 1/3 |
| Full page and writer | 6/6 | 3/3 | 3/3 |

The article shows the cost of missing context. For “How many Chinese logic questions were there?” the [selected regions](gpu/article-1/guided-view.png) led to [128](gpu/article-1/guided-written.png), the size of a different experiment. The [whole page](gpu/article-1/wide-view.png) led to [1,389](gpu/article-1/wide-written.png). Only the latter answered the question. Both modes correctly wrote 99.84 seconds on the timing question.

We fixed [the nine requests](sources/requests.json) before the run. Full matches under normalized alphanumeric comparison also passed the extra check preserving separators in numeric answers. These are two versions of a constructed notice and a page from our own paper. They test the application on inspectable inputs. For generalization see [the separate evaluation on search pages](../document-eye/).

### Other ways to ask

Both the [CPU run](cpu.json) and [GPU run](gpu.json) used Chromium and the local HTTP interface. With the same short passage, [typed input](gpu/typed/), [token IDs](gpu/ids/), [saved glyphs](gpu/glyphs/) and a [question image](gpu/q_image/) yielded the same selected sites, ink, reading and stop within each run. The answer included extra words. Agreement across formats alone does not guarantee accuracy.

Without an attached document, the local writer [translated a sentence](gpu/ask.png) as “This bridge was built last year.” For 馬 it drew on an illustrated [reference sheet](gpu/illustrate/reference.png). The [returned stream](gpu/illustrate/answer.eqg) begins with the third and first drawings in that sheet, in the requested oracle bone and seal order. The prose is generated commentary. The forms are retrieved illustrations. This example does not authenticate the historical interpretation.

[![Two historical forms followed by the model's explanation](gpu/illustrate/sheet.png)](gpu/illustrate.png)
