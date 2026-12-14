# Read and change an answer before it has a spelling

[Chinese local example](http://127.0.0.1:8180/write?example=qa) · [English controls](http://127.0.0.1:8180/write?example=qa&lang=en) · [Training](../training.md) · [Measured performance](../README.md)

Who put the first photograph in the album? The question and the short story on the left are example inputs. The two pictures on the right are the writer's answer. Press **开始书写** to run it again, then change who did what in the story and try again. The optional second pass reads the two pictures as 小周.

[![The Chinese question, original paragraph and the two answer cells in the local writer](qa_ink.png)](qa_ink.png)

On a workstation with the local model files installed, start `python -m radial.stream_desk --port 8180 --local-plates` from the repository root. The links use the loopback address of that computer. A checkout alone lacks the [trained writer weights](../training.md), the local page and symbol resources and any private library. The browser run used the assistant profile and the historical collection. No external language model supplied its answers.

## Send a picture in the middle of a question

1. Place the cursor between two words. Paste an image or choose **Insert image**. Review the detected cells in their reading order. A broken stroke or the wrong orientation can change the sequence. You can keep a single image intact.
2. Select a cell on either side. Download its original pixels or [insert one picture in another position](marks/). An image does not need a character name. Where available, the collection can show a similar drawing separately.
3. Select a reply cell, redraw it or replace it, and ask the writer to continue. The prefix that returns to the model consists of pictures and action boundaries. Later choices can change. Save the original answer before making an edit.
4. Read as text only if desired. The display keeps a picture when the interpreter cannot give it a sufficiently confident spelling. A high score still permits errors.

[![Inspecting a coloured mark among typed characters](marks/en-input.png)](marks/zh-input.png)

The [mixed input run](input/zh_response.png) illustrates a failure. The question includes a coloured drawing. The model copied part of the unrelated sample passage instead of describing the mark. The command interface preserved the mark throughout.

## Verification

All three browser checks ran against the [same final fit](../fit.json) on CPU. The [writer check](browser.json) issued 24 requests. The [input check](input/browser.json) issued 38. The [individual cell check](marks/browser.json) issued 42, including 26 operations on single marks. Together these are **104 interface requests**, including previews and exports. The [hashes](screens.json) identify the four published screenshots and all three receipts.

The photograph question is an authored example. The writer stopped after two actions. In the 山 history example, the shelf returned no record and the writer stopped after nine actions spanning eleven cells. The translation example used its entire 128-action allowance without stopping. Inserting a picture and keeping the same bytes tests transport. Answer quality is measured on [separate test collections](../README.md). The [replay](../replay/) also distinguishes identical choices from identical pixels across CPU and GPU.
