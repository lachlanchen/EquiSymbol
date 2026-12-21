# Quoting the word on the sign

[Application](../../../equisymbol/quote_print.py) · [Data and design](protocol.md) · [Method](method.md) · [Lean proof](../../../research/formal/PrintedAddress.lean) · [Photograph credits](examples.md)

A useful reply to “What number is on the bus?” might include the number itself as it appears on the bus. Its outline, script and surrounding marks can matter even when two numbers have the same transcription. This reader produces two separate glyph streams. It writes a short reply and returns a proposed crop from the original photograph. Each can be used as another input. They sometimes contradict one another.

## The size of a word

The reader located **935 of 1,584 words**. A matched reader selecting visual patches located 581. For 608 words shorter than one row of patches, the counts were 279 and 68. In each case we required the selected region to cover at least half its union with the box around the requested word. Predicting coordinates within patches made even very small answers accessible.

| Selection | All 1,584 | Short 608 | Other 976 | Narrower 1,159 | Both location and spelling, all |
|---|---:|---:|---:|---:|---:|
| Whole photo | 1 | 0 | 1 | 0 | 0 |
| Fixed rectangle | 2 | 0 | 2 | 2 | 2 |
| Earlier region detector trained on VizWiz | 243 | 15 | 228 | 155 | 214 |
| Matched patch classifier | 581 | 68 | 513 | 387 | 523 |
| Top site, distributional loss | 921 | 280 | 641 | 628 | 825 |
| Median edges, distributional loss | **935** | 279 | 656 | 635 | **840** |
| Top site, absolute loss | 965 | 277 | 688 | 661 | 854 |
| Median edges, absolute loss | 970 | 275 | 695 | 664 | 853 |

The primary reader, median edges with distributional loss, gained 471 words and lost 117 relative to the matched classifier. The difference was 22.35 percentage points, with a paired 95% interval of 19.48 to 25.25. Correct spelling and location together increased from 523 to 840 (20.01 points, 17.27 to 22.72). Distributional training lost to the simpler absolute-distance loss by 35 locations (−2.21 points, −4.18 to −0.25). Its edge score was better, 0.1024 against 0.1067, yet the overlap rule preferred the other decisions. The [edge error bound](method.md) was below one in only 188 cases for the primary reader.

### Did the question matter?

Replacing the question on the same photo reduced location hits from 935 to 273. The primary reader found **both** requested words on 60 of 159 photographs with two disjoint targets. Its two locations matched both reversed targets on zero. The patch classifier located both on 20 and the absolute-distance reader on 62. On these tests the question changes which word the reader returns.

Spelling alone was correct on 1,296 of 1,584 questions. The primary reader found the word without spelling it correctly 95 times. It spelled it correctly but missed the region 456 times. All heads shared the same written reply.

## The station directory

[Photograph of Central station](sources/station.jpg) · [All prompts and attributions](examples.md) · [All 29 runs](product.json)

On this 2022 photograph, the writer supplied the expected letter for 11 of 11 questions in English and 10 of the 11 Chinese counterparts. The 22 prompts concern one directory. The images below show what the reader actually returned. You can click each crop to inspect the lossless PNG.

| Destination on the sign | Printed question | Writer | Region selected by the model |
|---|---|---|---|
| Li Yuen Street (East & West), C | [English](examples/en-C/question.png) | [C](examples/en-C/answer.png) | [![B instead of C](examples/en-C/word.png)](examples/en-C/word.png) |
| 利源東／西街, C | [中文](examples/zh-C/question.png) | [C](examples/zh-C/answer.png) | [![C on the sign](examples/zh-C/word.png)](examples/zh-C/word.png) |
| 遮打大廈, E | [中文](examples/zh-E/question.png) | [J](examples/zh-E/answer.png) | [![A instead of E](examples/zh-E/word.png)](examples/zh-E/word.png) |

Reading the three crops visually exposes two distinct errors. In the first row a correct reply points to the wrong letter. In the last row neither output matches the letter beside the destination. All directory crops are from FAIWOODAS Shaumi, Wikimedia Commons, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). These examples illustrate model behaviour on an old photograph. They should not be used for navigation.

On the [Mercer Street photograph](sources/mercer.jpg) the reply was [MERCER](examples/mercer/answer.png) and the [region](examples/mercer/word.png) showed the word. A [second reading](examples/again/) took just that returned glyph as its page and gave the same spelling. The [photographed question](examples/mercer/question.png), [glyph packet](examples/mercer/question/glyphs.eqg) and token sequence reproduced the question pixels, source location, selected glyph and complete written reply of the visual text request. Direct text conditioning changed the answer to “Mercer” and moved the crop. On [Whitty Street](sources/whitty.jpg), the answer [B1](examples/whitty/answer.png) was correct but the [crop](examples/whitty/word.png) clipped the B. The Mercer Street and Whitty Street photographs and crops are respectively by Garblesohong ([CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)) and YoshikiAsir ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)), Wikimedia Commons.

## Try a photograph

Install the [shared reader](../shared-reader/) with its 8B visual checkpoint. For a small checkout use the current branch and [printed-address-files.txt](../../../printed-address-files.txt). The older pinned shared-reader revision predates the word locator.

```sh
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git sign-reader
cd sign-reader
rev=$(git rev-parse origin/main)
git show "$rev:printed-address-files.txt" | git sparse-checkout set --no-cone --stdin
git checkout --detach "$rev"
```

From the project root choose a new output directory.

```sh
python -m equisymbol.quote_print \
  --page evidence/stream-v1/printed-address/sources/mercer.jpg \
  --text 'What is the first English word on the white street sign?' \
  --out mercer-reading
```

Choose `--mode absolute` for the other coordinate model. Supply a question with `--glyphs`, `--image` or `--tokens` in place of text. A written answer goes to `answer.eqg`, the selected region to `word.eqg` and `word.png`. Read that cut again with a new question.

```sh
python -m equisymbol.quote_print --page mercer-reading/word.eqg \
  --text 'What word do you see?' --out mercer-again
```

Both heads always offer a crop. An answer can name something that is missing or outside the visible area. A clipped word or unrelated patch can look convincing. Check the whole source before relying on a proposed region.

## Evidence and costs

[TextVQA](https://textvqa.org/dataset/) provides human answers. [TextOCR](https://textvqa.org/textocr/dataset/) provides word shapes. We used a proxy for the desired area. At least six of ten people agreed on one spelling and exactly one legible TextOCR word matched. This rule retained 1,584 of 5,000 validation questions on 1,349 photographs. The narrower group excludes an answer appearing inside the question and requires at least five legible words. Intervals use 10,000 paired resamples of photographs. The validation set has been used in earlier research here. No official test results are reported.

Training took one observation of the [Ink writer](../ink-prediction/) on each of 6,468 training questions. There were 3,176,171 spatial positions. Recording took 1,113 seconds. Three fits of 14 epochs each, 2,842 updates per model, took 57 seconds together including checks on the same RTX 4090 D. The two coordinate heads have 107,845 parameters each and the patch head has 107,585. The reader behind each head has 8,783,292,038 parameters, including a pretrained Qwen3-VL-8B-Instruct backbone.

Median elapsed time over 3,168 calls was 237.6 ms from the decoded picture and question to all compared selections and the primary crop packet. The main coordinate head itself took 3.84 ms at the median. The first number excludes checkpoint loading, JPEG decoding and filing the evidence. Peak GPU allocation for this evaluation was 17.83 GB. The public command also reads the source through the image interface and saves the full page. The [application check](product.json) has separate timings.

[Selection](source.json) · [Source recording](record.json) · [Fits](fit.json) · [Emissions](emit.json) · [Packet replay](seal.json) · [Results](result.json) · [Independent recount](recount.json)

The [weights](../../../models/glyph-stream/printed-address/) accompany the inference code. The [recount](../../../research/printed_address/recount.py) rejoined original polygons and checked 25,344 regional decisions, the 159 pairs and the reported intervals. Original benchmark photos and annotations are required for a replay.
