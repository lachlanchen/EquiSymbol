# What can a reader do with a stream of glyphs?

[Read a pictured question and page in one browser tab](open-reading/) · [Try it](https://lachlan.lazying.art/EquiSymbol/read.html). The reader found exact answers for 202/256 English and 164/256 Chinese questions on held-out prints. The [examples](open-reading/examples/) contain the actual reusable two-layer replies.

[Open the viewer](https://lachlan.lazying.art/EquiSymbol/marks.html) · [Run the application](../../docs/reading.md) · [Use the Python interface](../../docs/glyphs-cli.md#python) · [Trace the mathematical claims in Lean](../../docs/reading-mathematics.md)

A page can arrive as a picture, typed text or a file of marks. The reader can return a strip of the original print. Each output mark keeps its image, even if no character name is available. Another reader can use the returned strip as input.

[Read a saved answer again](paragraph-png/). The paragraph PNG preserves the physical marks and their order. See the [Chinese question with the saved glyphs](paragraph-png/reader/phone/zh-print-solar-second-png.png), the [English notice](paragraph-png/reader/desktop/note-2-photo.png) and all 3,809 checks on returned passages. [Compare the training results on full document scans](page-memory/).

[![The two historical forms in the viewer](reopened-answers/desktop.png)](reopened-answers/)

**Try a case where transcription loses the answer.** The two images above both stand for 樊. Return the bronze form first, then the seal form. Now reverse the request. A transcript of two identical modern characters would conceal a mistake. [Compare the two questions](point-and-read/) and [rearrange the answer](reopened-answers/). Both drawings come from the linked Wikimedia Commons entries.

## Follow a question through the model

Start with [the original picture](visual-desk/camera/page.png) and [a picture of a question](visual-desk/camera/ask1/question.png). The reader returned [two visible digits](visual-desk/camera/ask1/answer.png). Save [the actual EQG](https://raw.githubusercontent.com/lachlanchen/EquiSymbol/main/evidence/stream-v1/visual-desk/camera/ask1/answer.eqg) and choose **Open EQG** in the viewer. [Four questions about this passage](visual-desk/) include the next step of reusing two different answers in a calculation. These are worked examples. The test populations below have separate sampling rules.

| Task | What the reader saw | Result and scope |
| --- | --- | --- |
| [Return drawings in the requested order](point-and-read/) | A rendered question about a dictionary entry | A 247,430-parameter pointer with a catalogue returned both forms in both orders and fonts for all 96 headings queried in English and 64 of the same 96 queried in Chinese. The pictures came from the catalogue. |
| [Locate a short answer](screen-energy/) | A paragraph and a question in two pictures | On 192 SQuADShifts paragraphs with two questions each and two layouts, Lines gave 543 exact answers in 768 trials. It also found the right print in 518. Changing the page reduced first-question accuracy to 0 of 192. |
| [Read offline in a browser](portable-lines/) | All 768 pairs again, inside an offline browser | The browser build gave 544 exact answers and located 519. This tests deployment on the same inputs. |
| [Carry evidence forward](turn-memory/) | A printed CoQA passage and successive questions | On 7,483 follow-ups, retaining the previous question added 4.57 points of word F1. Carrying the earlier distribution of attention added another 1.00 point. |
| [Answer from customer reviews](review-reading/) | 2,140 questions about reviews, some without an answer | The mean of answerable word F1 and correct refusal rose from 40.26 to 52.31 with calibration and to 60.73 after adaptation. |
| [Read the same language in different hands](writing-hands/) | Chinese questions on passages in two unfamiliar fonts | Training with a wider variety of forms raised exact answers from 16 to 73 of 512. That leaves 439 misses. |
| [Answer one question and decline another](retained-answers/) | Two accounts of the same film, on pictures | The bilingual model with constrained cutoffs got both decisions right on 7 of 68 pairs. The earlier reader got 6. The interval includes zero. |
| [Read both sides of a mark](two-sided-ink/) | Two successive questions on difficult Chinese print | Two-sided context raised exact answers from 127 to 142 of 904. Most questions still failed. The [desk](two-sided-ink/desk/) preserves the original shapes. |
| [Put an answer into a question](question-desk/) | Use a strip on another page in English or Chinese | The local reader returned both facts in eight eclipse demonstrations. In [128 pictured problems](answer-bridge/) it solved 33. Training raised that count to 74 or 75 and missed the English retention requirement. |
| [A personal quotation course](notice-lessons/) | Both question and passage supplied as pictures | 1,205 exact answers on 3,809 questions with Small, 1,260 with Full. Among 497 questions needing a long answer, Small returned 102 exact quotations. |
| [Keep earlier answers while learning a second step](retained-actions/) | Two supplied questions on printed English pages | Both correct rose from 15 to 33 of 92. The selected reader kept 101 of the original 105 English successes. Exchanging the first replies reduced final hits from 41 to 26. |

These rows use several trained readers, including different task heads and cameras. Their sample sizes and metrics differ. No combined accuracy is defined.

## Trace training, inference and cost

* [The bilingual course](answer-address/course.json) combines 231,446 supervised questions. [Page](answer-address/page.json) made two passes. Its 26,678,215 parameters count the learned reader. The region camera and fixed rendering assets cost extra. The [later fit](retained-answers/fit.json) changes two cutoffs using 4,195 reserved training observations. [Inspect the English and Chinese answers](retained-answers/#a-worked-example-in-two-languages), including the failed calculation.
* [The parameter and runtime comparison](screen-energy/) includes the line camera in Lines. On the pictured English questions, the 32.17-million-parameter system and Qwen3-VL-8B returned 543 and 267 exact answers. [Two alternating passes](paired-clocks/) on one board yielded **134.3 times as many exact answers per board joule** for Lines, with a 95% interval of 106.2 to 171.1. That measures resident inference on this particular short-answer test. It excludes training and host energy. It does not predict conversation speed or general writing quality.
* [The paired stream test](paired-stream/) asks what is lost by keeping just a transcription or just a drawing. Saving both layers reproduced all 26 earlier answers on cyclone reports. Only nine were correct and located. The [viewer check](reopened-answers/) concerns file fidelity alone.
* [The native application](../../docs/glyphs.md) can run on the CPU. [Daily](../../docs/daily.md) also offers a pretrained companion for longer writing. The two routes have different costs and limitations. A local clone provides the code, worked examples and the public viewer. Some checks require private data and locally fitted states.

The English screen comparison used new paragraphs and questions from previously studied collections. Wikipedia titles recur. Prior exposure of pretrained models to these public corpora is unknown. Other comparisons reuse test cases explicitly to measure transfer and fidelity. The linked studies give the source rules, comparisons, stops, denominators and error checks. Hashes identify the recorded inputs and outputs. They cannot establish that an answer is correct.
