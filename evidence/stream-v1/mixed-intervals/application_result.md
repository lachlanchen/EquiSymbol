# When to ask for a visible interval

[Study](README.md) · [Local checks](application.md) · [Timing and samples](application.json) · [Recorded screens and streams](studio/)

Use the paragraph reader when a short extract can answer the question. In this experiment the same request form produced either a weekday in letters or a single drawing with no character code. The model answered all eight questions in the small demonstration. It fell short on the longer article test, so this option remains separate from the installed edition.

## Find a drawing, then read a day

On the training workstation, from the project directory, open `tools/ilm-intervals` with the GPU free. Select **Ask a page**, then **Paragraph · Select a span** under **Type of print**. Open one of the English or Chinese notices below. Type the question about the north gate. The two answers on each page come from the same model. No hand crop or output type is provided. A suggested answer can be saved as a paired `.eqr` file for later use.

| Notice | Question | Returned | From | Until | Mass | Exact | Reused |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [en-0-0](studio/en-0.png) | What is the seal at the north gate? | [“[mark]”](studio/en-0-0-reply.eqr) | 30 | 31 | 1.0000 | Yes | Yes |
| [en-0-1](studio/en-0.png) | On which day does the north gate open? | [“Monday”](studio/en-0-1-reply.eqr) | 51 | 57 | 0.9830 | Yes | Yes |
| [en-1-0](studio/en-1.png) | What is the seal at the north gate? | [“[mark]”](studio/en-1-0-reply.eqr) | 30 | 31 | 1.0000 | Yes | Yes |
| [en-1-1](studio/en-1.png) | On which day does the north gate open? | [“Friday”](studio/en-1-1-reply.eqr) | 51 | 57 | 0.9842 | Yes | Yes |
| [zh-0-0](studio/zh-0.png) | 北門的印記是什麼？ | [“[mark]”](studio/zh-0-0-reply.eqr) | 6 | 7 | 0.9983 | Yes | Yes |
| [zh-0-1](studio/zh-0.png) | 北門在星期幾開放？ | [“星期一”](studio/zh-0-1-reply.eqr) | 11 | 14 | 0.7418 | Yes | Yes |
| [zh-1-0](studio/zh-1.png) | 北門的印記是什麼？ | [“[mark]”](studio/zh-1-0-reply.eqr) | 6 | 7 | 0.9984 | Yes | Yes |
| [zh-1-1](studio/zh-1.png) | 北門在星期幾開放？ | [“星期五”](studio/zh-1-1-reply.eqr) | 11 | 14 | 0.7866 | Yes | Yes |

The first position is 0. Until is the first position beyond the answer. A [mark] in a text preview stands for an unnamed shape. Inspect the returned file for its strokes. Reused requires the same answer on reopening both source and question. These are the same authored notices as in the [previous trial](../mixed-quotes/application.json). They pair real historical forms with invented locations and days.

The model succeeded on 8 of eight original questions. In the first layout of each language, it answered 4 of four with pictured questions and 4 of four on fully typed material using A and B in place of the drawings. The desktop and phone-sized browser checks compared the actual page, question, chosen location and downloaded reply and reopened the answer with **Read only**.

## An irrelevant answer can look convincing

| Notice | Reply to the missing subject | Mass |
| --- | --- | ---: |
| en-0 | “[mark]” | 0.9304 |
| en-1 | “[mark]” | 0.9547 |
| zh-0 | “[mark]” | 0.7141 |
| zh-1 | “[mark]” | 0.7586 |

The two gate notices in each language give no information about the east gate. We asked about its opening anyway. The displayed probability is the fraction of the model's mass placed on this interval among legal stretches of the reading. There is no separate outcome for missing evidence.

All four questions about the missing gate drew a picture from another location. The highest of the four misplaced answers took 95.5% of the probability. A strong preference among locations can coexist with no evidence for the subject.

## Replay

In the first 16 recorded observations in the [article comparison](grade.json), 32 of 32 requests reproduced the exact returned glyphs, bounds and stop. The maximum change in selected probability was 0.00e+0. Reusing the earlier page streams removes the camera as a source of variation. The Quick quote response and the two earlier writing controls repeated after the interval questions. The first two writing controls took 47.0 seconds including loading. GPU peak allocation for the trial was 9.59 GiB on one RTX 4090 D.

[Desktop, sign](studio/desktop-en-0-0.png) · [Desktop, day](studio/desktop-en-0-1.png) · [Phone layout, sign](studio/phone-zh-0-0.png) · [Phone layout, day](studio/phone-zh-0-1.png)

The workspace keeps the local model and weights on the training machine. The public examples include the full original notices, the assigned crops and the two-layer replies. The screenshots use a desktop browser at two viewport sizes.
