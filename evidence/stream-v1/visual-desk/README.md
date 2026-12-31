# A second reading starts with the marks of the first

[Run the reader](../../../docs/glyphs.md) · [Use it from Python](../../../docs/glyphs-cli.md) · [Read a screenshot](https://lachlan.lazying.art/EquiSymbol/reading/camera.html) · [Inspect a calculation](https://lachlan.lazying.art/EquiSymbol/reading/calculation.html)

On the four pictured questions below the model retrieved **147, 51, 109 and 66**. We fed the last two answers directly into another reader as parts of a new passage. It chose their two locations, selected absolute difference and returned **43**. The [source of the two numbers](camera/joined/page.eqg) and the [result](camera/joined/answer.eqg) are glyph streams.

[![The two pictures in the local application](screens/photos.png)](https://lachlan.lazying.art/EquiSymbol/reading/camera.html)

## Two pictures and four questions

The [source picture](camera/page.png) shows our [published evaluation of receipt scans](../marked-evidence/example/). It is a proportional rendering of an existing project note. We asked the four questions in order, each as a separate image. The fourth used the preceding question. The answer keys below were known before this check. The exercise illustrates reuse. Test accuracy belongs to the [pictured passage comparison](../desktop-reading/), [arithmetic comparison](../paragraph-arithmetic/) and [longer reports](reports-result.md).

| Input | Subject | Reference | Returned marks and packet | Exact |
|---|---|---:|---|---|
| [Question 1](camera/ask0/question.png) | Scans | 147 | [![Reader output](camera/ask0/answer.png)](camera/ask0/answer.eqg) | Yes |
| [Question 2](camera/ask1/question.png) | Company keys | 51 | [![Reader output](camera/ask1/answer.png)](camera/ask1/answer.eqg) | Yes |
| [Question 3](camera/ask2/question.png) | Correct totals after adaptation | 109 | [![Reader output](camera/ask2/answer.png)](camera/ask2/answer.eqg) | Yes |
| [Question 4](camera/ask3/question.png) | Correct totals before adaptation | 66 | [![Reader output](camera/ask3/answer.png)](camera/ask3/answer.eqg) | Yes |

We took the last two answers as glyph packets, added short identifying phrases and asked “How many more totals did the adapted reader get right than the five-field reader?” The numbers were copied cell for cell into the [new page](camera/joined/page.png). [The program](../../../equisymbol/compose.py) can recover the source cells from the recorded boundaries. It accepts unknown drawings, which prevent a complete text export.

The combined page had 83 marks. The number reader picked marks 24–26 and 68–69, counting from one. It also returned 43 on the full original screenshot. In an artificial control we placed the first reply (147) in the third reply’s position. The same question then returned **81**. The learned model chooses operands and an operation. An arithmetic routine computes the value.

One other attempt failed. When we gave the screenshot reader only the original crops and first question as two EQG files, it replied **unknown** instead of 147. Every input cell survived. The crop file omits the camera’s proposed reading, which the model used on the original image. The [saved reading](https://lachlan.lazying.art/EquiSymbol/reading/camera.html) preserves both views for inspection. A packet of raw shapes and a complete reading serve different purposes.

[![The returned quantity](camera/joined/answer.png)](camera/joined/answer.eqg)

Both the foreground application and a separate Python process produced the same input and output packets, operation, operand locations and answer PNG for the joined page. [Design](calculation.md) · [Results](camera.json) · [Browser replay](../../../research/visual_desk/linked.py)

## What survived saving and opening

The [first question](https://lachlan.lazying.art/EquiSymbol/reading/first.html) and the [follow-up](https://lachlan.lazying.art/EquiSymbol/reading/second.html) use the original project's marked inputs. [Desktop](screens/desktop.png) and [narrow display](screens/phone.png) show the same application. The two saved readings, the screenshot example above and its calculation each contain that run’s pictures and downloads. A saved file can be opened offline. It performs no further inference.

The initial browser check issued 13 calls and verified 7,186 marks in 43 packets. It checked a returned answer in each input field, native IDs, an unnamed sign, a selection across sign boundaries, a failed upload and a new reading. After shutting down the server we opened six readings at both widths and verified 168 downloads. We checked saved cells against their corresponding PNG regions. These counts include the second viewport and repeated questions. The separate screenshot and calculation files added four openings.

| Application checks | Desktop | Phone |
|---|---:|---:|
| Questions with and without evidence | 10 | 10 |
| Historical drawings | 8 | 9 |
| Previous passages and calculations | 8 | 8 |
| A page read six times | 6 | 6 |
| Tropical cyclone reports | 2 | 2 |
| Review evidence | 6 | 6 |

The table counts observations in a desktop browser and its phone emulation. It includes refusals and unsuccessful readings. The book check returned 96 drawings in 16 replies. We selected one drawing without a spelling and used its exact packet as a new page. We also transferred a six-question session between two browser contexts in both directions. All six bookmark files matched the other traversal.

## Reading several questions on one page

An application can keep a page in memory while the reader asks the next question. We compared opening the page anew with keeping it open. Each time pair gives seconds for fresh / open. The last column divides total fresh time by total open time on the source pictures. The two passes alternate which method runs first. The counts include both passes.

| Reader | Turn pairs | Pass one | Pass two | Both on pictures | Ratio |
|---|---:|---|---|---|---:|
| Passage | 64 | 49.61 / 25.29 | 50.58 / 25.53 | 99.31 / 50.15 | 1.98 |
| Conversation | 64 | 42.75 / 25.20 | 43.35 / 25.58 | 85.33 / 50.08 | 1.70 |

On these 60 picture turns per reader, the passage reader saved 49.16 seconds and the conversation reader saved 35.25 seconds. Both readers returned identical answer packets, locations and decisions by either method. Resuming from a compact conversation record changed a probability by at most 0.00000335. We verified resets and interleaved pages. These times cover single-client use on one CPU thread. The independent [number reader](../number-questions/) remains in single-question mode.

The independent service was limited to one CPU and 10 GiB of memory. It reached 1796.7 MiB across the recorded browser checks, with swaps disabled. A separate process drove Chromium. The desktop measurements exclude the optional writing companion. Reader weights and licensed books remain local. [Sequence method](sequence.md) · [Durations](sequence.json) · [Delivery checks](delivery.json)

## Scope of the checks

All replies here came from the trained local models. A person selected the questions, wrote the connecting phrases and chose the readers. The program did not plan the sequence. Returning the same answer after reopening a page says nothing about its correctness. No companion model supplied a response.

The first desktop run stopped because the verifier left a browser response unread on Clear. The verifier now accepts the expected cancellation on that action only. The first passage and arithmetic replay compared a framed file to an unframed preview. We checked the two layouts against their own references on the next run. A fast series of downloads reached the browser’s automatic download limit. Pacing the downloads let us verify every file. The model and its output rules were unchanged.
