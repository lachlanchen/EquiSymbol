# Four writing tasks in one process

[Training and retention](../shared-courses/) · [Test plan](protocol.md) · [32 comparisons and 7 examples](verify.json) · [Code](../../../equisymbol/single_writer/) · [Reproduction](../../../research/single_writer/)

One model answered all four kinds of request in one session. It loaded the common update once. Watching the four separate weight files recorded no opens. On 32 benchmark replays, 28 inputs matched the batched recording and 25 of those kept the identical response. The pooled fit missed three of the eight statistical retention limits. The installed reader still uses its individual fits.

## Ask for a quotation or a calculation

On the prepared workstation run `ilm-single-writer`. A local browser window opens when the model is ready. The question type comes from the button. The model sees a supplied passage only when the task uses one. To answer from a picture put it in the passage box, add the question and save the reply. The EQR file contains both the original marks and the proposed reading. For a worked answer use Show steps. Read the equations and compare the quantities with the source.

[![A worked question in the browser](examples/desktop-work-en.png)](examples/desktop-work-en.png)

Use Ctrl+C to close the server. Each shell invocation below starts the same model afresh. Use new names for the output directories.

```bash
p="$HOME/ProjectsLFS/RadialSpacesLearning/evidence/stream-v1/single-writer/examples"
ilm-single-writer --file "$p/notice0-page.png" --question-file "$p/notice0-ask.png" --out page
ilm-single-writer --file "$p/work-zh-page.png" --mode work --out steps
ilm-single-writer --file "$p/work-zh-picture-source.eqr" --mode work --out repeat
```

## A change inside the stream

The question asks about the date. After changing the 0 in 30 July to a 1 in the saved stream, the returned date changed from 30 July to 31 July. The system answered 八点 on the bus notice. The returned wording occurs once on this notice. On both English and Chinese problems the final-number instruction gave a wrong answer. Asking the same weights for steps produced 75 and 157, both correct.

Open the [first stream](examples/notice0-text-source.eqr) or the [edited version](examples/edit-source.eqr). The changed site is glyph 70 counting from one. Both the captured plane and the reading plane received a new glyph. The reader accepted the same saved [question](examples/notice0-text-question.eqr) with both. When a returned reply became the next passage, the answer to ‘Which date appears in the response?’ was “30 July”.

| Example picture | Typed reply | Reply from pixels | Tokens match typing |
| --- | ---: | ---: | ---: |
| [Date](examples/notice0-page.png) | 30 July | [30 July](examples/notice0-picture-answer.eqr) | yes |
| [Bus](examples/notice1-page.png) | 八点 | [八点](examples/notice1-picture-answer.eqr) | yes |
| [Translate](examples/translate-page.png) | 读书会每周二在格林街图书馆举行， 周五在城市博物馆举行短途参观。 | [读书会每周二在格林街图书馆举行， 周五在城市博物馆举行短途参观。](examples/translate-picture-answer.eqr) | yes |
| [Show steps, EN](examples/work-en-page.png) | 14*8=112; 112-37=75 &#124; 75 | [14*8=112; 112-37=75 &#124; 75](examples/work-en-picture-answer.eqr) | yes |
| [Show steps, ZH](examples/work-zh-page.png) | 18*12=216; 216-59=157 &#124; 157 | [18*12=216; 216-59=157 &#124; 157](examples/work-zh-picture-answer.eqr) | yes |
| [Last number, EN](examples/number-en-page.png) | 79 | [79](examples/number-en-picture-answer.eqr) | yes |
| [Last number, ZH](examples/number-zh-page.png) | 145 | [145](examples/number-zh-picture-answer.eqr) | yes |

Each row uses a public demonstration. The token condition passed the model the vocabulary indices of both inputs when present. It had to reproduce the entire typed answer file and its stop. The image condition used the typeset passage and, for the two page questions, a separate picture of the question. Reopening each saved input recovered the original decision trace. These examples check file handling and response to changes. They contribute no accuracy credits.

## Different batch sizes

| Question form | Issued | Same input | Same output | Both | Same path | Different scores |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| number-picture | 4 | 4 | 4 | 4 | 4 | 4 |
| number-typed | 4 | 4 | 4 | 4 | 4 | 4 |
| read-en | 4 | 4 | 4 | 4 | 4 | 4 |
| read-zh | 4 | 4 | 4 | 4 | 4 | 4 |
| translate-picture | 4 | 0 | 2 | 0 | 0 | 0 |
| translate-typed | 4 | 4 | 1 | 1 | 1 | 1 |
| work-picture | 4 | 4 | 4 | 4 | 4 | 4 |
| work-typed | 4 | 4 | 4 | 4 | 4 | 4 |
| All | 32 | 28 | 27 | 25 | 25 | 25 |

Each row schedules the first four cases of one kind from the earlier comparison. Same input requires both page and question packet hashes where applicable. Same output requires identical reply and any cited interval, with the same termination. Both requires input and output equality. Same path counts identical decisions on identical inputs. The last column counts nonzero probability differences along those paths. Their largest absolute change was 0.03508. We sent 24 of the recorded translation and arithmetic streams through the application again and recovered the same decisions and scores. All three changes on unchanged inputs were typed translations. All four different inputs were printed pictures for translation. Two kept the same final packet. We count those four as changes of input and cannot attribute any difference in their answers to batching alone.

## What ran

The application loaded a pretrained Qwen3-4B body, the project’s visual input and writing layers and the `f7e5a249b1d04231`… update and no task-specific update. The check watched the five weight files directly. The program compared the update signature during 135 calls. Loading took 40.65 s and the complete check took 127.55 s, with 9.59 GiB peak GPU allocation. These times include validation work. The two browser sizes made 22 local requests and no observed requests off the local origin. [Phone view](examples/phone-notice1.png) · [Translation view](examples/desktop-translate.png).

This entry point uses the workstation files, including the pretrained projection and the terminal weights. It can refuse to load when the GPU is in use. For ordinary questions without the large model, the [CPU reader](../ready-studio/) stays available.

## Which changes reach the language model?

The paired file contains the original cuts and the proposed reading. We ran both cameras again on every original English translation image. The earlier camera reproduced all archived observations. For the first four printed requests the installed camera reproduced the four complete input files used in this application check. The cuts differed on all four. The proposed marks and the runs supplied to the writer matched on all four. The changed cuts alone therefore cannot explain the two changed replies. Running a group together and running it singly still warrants a separate check.

| Collection | Images | Same paired file | Same original cuts | Same proposed reading | Same input runs | Exact earlier | Exact installed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Typeset | 329 | 13 | 13 | 323 | 323 | 319 | 315 |
| Screen | 43 | 2 | 3 | 27 | 27 | 23 | 23 |
| Together | 372 | 15 | 16 | 350 | 350 | 342 | 338 |

Exact here measures recovery of the English source marks. Against 35,223 letters, spaces and punctuation marks, the number of edits rose from 112 to 120. Five images improved and thirteen worsened. The installed camera includes a learned correction and automatic tilt handling. This comparison cannot separate their contributions. Preserving the original ink lets a reader inspect the 22 changes in proposed readings without confusing them with the 357 changes of file. The [camera check](optics.md) took 135.4 seconds on one CPU. It used no translation targets or decoder calls. [Counts and software](camera.json).
