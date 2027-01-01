# Reading a pictured question about a pictured page

How much does reading a picture cost in answer accuracy? When both the question and passage were pictures, the reader returned an accepted answer on **202 of 256 English questions** and **164 of 256 Chinese questions**. Typing the same material gave 206 and 166. This comparison concerns short answers that can be quoted from one paragraph.

**[Open EquiSymbol Read](https://lachlan.lazying.art/EquiSymbol/read.html)** · [Use the offline version or Python](../../../docs/read.md)

The [experiment plan](protocol.md) fixes the task, sample, scoring and criteria before training. The [reservation](reservation.json) identifies 128 English and 128 Chinese paragraphs. Each had two questions with disjoint short answers. The [model notice](../../../equisymbol/open_reading/ORIGINS.txt) describes the sources and changes.

## One answer from the page

A randomly initialized line network learns to map image columns to printed marks. A first decision separates blank, the ordinary Latin set and an extension. The extension selects two coordinates in a 128 by 64 grid. Each image input produces a strip of original cuts and a strip of proposed readings. Each typed input is normalized, rendered as marks and passed to the same question reader. We retain the original image cells even when the network names them incorrectly or cannot name them.

The reader adapts the 12 blocks of [multilingual MiniLM](https://huggingface.co/microsoft/Multilingual-MiniLM-L12-H384/tree/6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf). It reads shapes, positions and learned groups of consecutive marks. Each group in the vocabulary carries 96 one-byte addresses, each selecting a shared vector of four coordinates. The network assigns a distribution to intervals of up to 96 glyphs on the page. An answer file keeps both the selected cuts and their proposed readings, including literal images. An incorrect selection can be preserved perfectly.

## Questions outside training

| Language | Inputs | Exact | F1 | Both questions | No interval | Unclassified answer cells |
|---|---|---:|---:|---:|---:|---:|
| English | Both pictured | 202/256 (78.9%) | 0.867 | 78/128 | 0 | 0 |
| English | Both typed | 206/256 (80.5%) | 0.879 | 82/128 | 0 | 0 |
| English | Replaced page | 0/256 (0.0%) | 0.004 | 0/128 | 0 | 0 |
| English | Replaced question | 3/256 (1.2%) | 0.035 | 0/128 | 0 | 0 |
| Chinese | Both pictured | 164/256 (64.1%) | 0.880 | 55/128 | 0 | 0 |
| Chinese | Both typed | 166/256 (64.8%) | 0.880 | 56/128 | 0 | 0 |
| Chinese | Replaced page | 0/256 (0.0%) | 0.045 | 0/128 | 0 | 0 |
| Chinese | Replaced question | 0/256 (0.0%) | 0.053 | 0/128 | 0 | 0 |

Exact requires a normalized match to an accepted answer. F1 measures overlapping word counts in English and character counts in Chinese. Missing answers score zero. We held the target fixed and replaced the page with a different title or replaced the question with its companion. The latter reuses the prediction already made for that companion. The three other conditions generated 1,536 input requests. The same page may occur in several requests.

| Language | Alternative | Gains | Losses | Print minus alternative (pp) | 95% interval (pp) |
|---|---|---:|---:|---:|---:|
| English | Both typed | 0 | 4 | -1.6 | [-3.6, 0.0] |
| English | Replaced page | 202 | 0 | 78.9 | [74.0, 83.6] |
| English | Replaced question | 199 | 0 | 77.7 | [72.6, 82.7] |
| Chinese | Both typed | 3 | 5 | -0.8 | [-3.1, 1.2] |
| Chinese | Replaced page | 164 | 0 | 64.1 | [57.8, 69.9] |
| Chinese | Replaced question | 164 | 0 | 64.1 | [57.8, 69.9] |

A gain is a question answered correctly only with the intact print. Intervals resample titles in pairs across conditions, 10,000 draws per language. For example, exchanging the two questions in Chinese cost every one of the 164 exact answers. The near tie with typed input coexists with imperfect transcription. Only 34 of 128 Chinese pages were transcribed without any error.

| Language | Input | Entire transcription correct | Character edits / source length | Error rate | Without spaces after normalization |
|---|---|---:|---:|---:|---:|
| English | Pages | 109/128 | 35/82736 | 0.042% | 0.043% |
| English | Questions | 256/256 | 0/16002 | 0.000% | 0.000% |
| Chinese | Pages | 34/128 | 330/62495 | 0.528% | 0.320% |
| Chinese | Questions | 239/256 | 26/4071 | 0.639% | 0.639% |

We printed the complete questions and pages in DejaVu Serif and AR PL UMing. Both faces were held out of camera training. These are new typesettings of real text. Photographs, handwriting, complex layouts, paragraphs beyond the 960-mark joint limit and arbitrary languages require separate tests.

We excluded shared training titles, duplicate questions and paragraphs sharing 47 consecutive normalized characters with supervised training. The selected paragraphs came from 48 of 48 eligible English titles and 128 of 773 eligible Chinese titles. Each supplied at most four paragraphs. Other readers have seen these development releases in earlier studies. We cannot exclude prior exposure of the multilingual initializer. [Output hashes](outputs.json) predate [scoring](score.json). We verified 28,709 returned marks from 1,536 emitted packets, including repeated uses. The [second calculation](check.json) recounts 2,048 scored conditions and the intervals. Both languages cleared the prespecified 30% exact threshold, the sample minimum and both exchange tests. The browser also passed its separate checks. This supports the reader for short printed questions with a checkable source.

## Inspect the two examples

These two short notices were written for the application separately from the evaluation. Both appear below, with the original outputs. Click a strip for the two-layer EQR file, or click its reading for the corresponding proposed glyphs. Coordinates count from zero and exclude the right endpoint.

[![English notice](examples/en-page.png)](examples/en-page.png)

[![Chinese notice](examples/zh-page.png)](examples/zh-page.png)

| Question | Input | Original cuts | Reader's interpretation | Interval |
|---|---|---|---|---|
| [Where does the group meet on Tuesday?](examples/en-question.png) | image | [![Green Street Library](examples/desktop-en-source.png)](examples/desktop-en.eqr) | [Green Street Library](examples/desktop-en-view.png) | [31, 51) |
| [Where does the group meet on Friday?](examples/en-page.png) | text | [![City Museum](examples/en-changed-source.png)](examples/en-changed.eqr) | [City Museum](examples/en-changed-view.png) | [105, 116) |
| [读书会的成员上午在哪里集合？](examples/zh-question.png) | image | [![海滨图书馆](examples/desktop-zh-source.png)](examples/desktop-zh.eqr) | [海滨图书馆](examples/desktop-zh-view.png) | [13, 18) |
| [大家下午去哪里参观？](examples/zh-page.png) | text | [![市博物馆](examples/zh-changed-source.png)](examples/zh-changed.eqr) | [市博物馆](examples/zh-changed-view.png) | [28, 32) |

Changing Tuesday to Friday moved the quotation from Green Street Library to City Museum. Changing the Chinese question from the meeting place in the morning to the afternoon visit moved it from 海滨图书馆 to 市博物馆. The first Chinese crop has a small fragment of neighbouring ink at its left edge. [The source record](specimens.json) lists each rectangle. The [browser test](browser.json) repeated the first reserved paragraph in each language, the two notices, changed questions, token input, damaged streams and unnamed shapes. It used a desktop window and a narrow mobile viewport in Chromium on the same workstation. The narrow run opened an offline file. [Python](python.json) used the same engine through Node.

## Online and offline verification

We opened the [public reader](online.json) in fresh Chromium. The only two requests fetched the HTML and model. The browser completed both examples with both questions and reopened the two answers. We recovered the complete model from the offline file the browser saved. A first inspection of the large network response failed when Chromium evicted it from its developer cache. The export check instead verifies the bytes kept by the application. The exported page matched the earlier local browser download byte for byte.

The [standalone build](installed.json) produced an alternative HTML file from the same model and a clean checkout. It passed the same six checks with networking disabled. [A separate test](../museum-screens/) uses website screenshots in English, simplified Chinese and traditional Chinese.

## Fitting and size

* [Camera](camera.json). 2,019,774 parameters. We rendered 196,608 lines and trained for 24,576 updates. See [training lines and fonts](strips.json).
* [Question reader](reader.json). 21,739,748 floating parameters plus 3,145,728 byte addresses. Of 87,599 [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/) and 10,142 [CMRC](https://github.com/ymcui/cmrc2018) training questions, the [training set](course.json) retained 85,903 and 10,079 with reachable answers. Training used answer-centred excerpts for long texts. We repeated Chinese questions three times per round, made four rounds and took 15,480 updates. A term comparing two questions on one page supplemented the interval objective.
* [Distributed package](export.json). 52,359,239 bytes, including the two networks, visual dictionary, atlas, browser computation and source notices. There are 23,759,522 fitted floating parameters before export. Token addresses and tied reader weights have separate functions. A claim about the size of one does not establish the other.
* The completed camera and reader fits took 390.1 and 435.9 seconds on one RTX 4090 D. Their whole-board counter differences were 109.4 and 127.6 kJ. Peak framework allocations were 5948.64 and 4536.56 MB. These are successful fit costs, excluding data preparation, external pretraining, evaluation and retries.
* [Reader recovery](fit-recovery.json) records an earlier full schedule whose GPU replay guard failed before saving. The final CPU restore is bitwise exact. The [first export check](export-recovery.json) compared unequal whitespace at two input boundaries. The [alignment correction](alignment/) supplies the omitted label map to image reading. Neither export correction changed the fitted package or the sample.

The camera and answer weights are trained here. The language initialization came from Microsoft. The reader quotes a page and has no answerability classifier. It can choose a plausible span for an impossible question.
