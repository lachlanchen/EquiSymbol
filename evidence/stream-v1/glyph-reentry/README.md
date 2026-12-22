# When the answer sends the eye back to the page

[Ask a question](#try-it) · [Search by sight](#find-a-mark-on-a-cpu) · [Design](protocol.md) · [Weights](../../../models/glyph-stream/glyph-reentry/) · [Exact score](method.md) · [Theory](value.md) · [中文](#中文)

Which exit letter is shown for Li Yuen Street (East & West)? The reader writes **C**. Its first location on the [station directory](../printed-address/sources/station.jpg) shows **B**. We gave a second visual network the answer as a strip of marks. It found the C on the sign.

| Request | Original location | With the answer as a visual query |
|---|---|---|
| [Li Yuen Street, C](../printed-address/examples/en-C/question.png) | ![B](../printed-address/examples/en-C/word.png) | [![C](examples/en-C/word.png)](examples/en-C/word.eqg) |
| [Pedder Street, D](../printed-address/examples/en-D/question.png) | ![D before the second look](../printed-address/examples/en-D/word.png) | [![K instead of D](examples/en-D/word.png)](examples/en-D/word.eqg) |
| [Mercer Street](../printed-address/examples/mercer/question.png) | ![Wide crop showing Mercer](../printed-address/examples/mercer/word.png) | [![Mercer](examples/mercer/word.png)](examples/mercer/word.eqg) |

Click a new crop for its editable packet. These are illustrations from the [24 fixed public queries](../printed-address/examples.json). The table shows the earlier discrepancy, the next English destination and the first street example. The writer gave all 11 expected English letters and 10 of 11 Chinese counterparts on the bilingual directory. Several different questions returned the same crop of K. On [Whitty Street](../printed-address/sources/whitty.jpg), the writer said B1 and the [new crop](examples/whitty/word.png) shows only B. For the Hong Kong photographs and derived pieces of signs see [authors, dates, source links and licences](../printed-address/examples.md). Crops keep the original pixels. The two illustrations of Central station come from FAIWOODAS Shaumi, CC BY-SA 4.0. The Mercer Street photograph comes from Garblesohong, CC BY-SA 3.0.

## A controlled change to what the reader sees

We kept 1,584 real TextVQA development questions about 1,349 photographs. At least six of ten human answers agreed on a word matching just one TextOCR annotation on the image. We use that rectangle as a proxy for where the answer is printed. This is the [earlier location panel](../printed-address/) with known results. The accompanying [source report](../printed-address/edition.json) identifies both editions. This test excludes many plausible requests, including those with several matching locations. It measures neither unrestricted question answering nor whether the original scene is factually reliable.

The original model writes the answer in glyphs and predicts a map of possible locations. A new detector proposes regions at three resolutions. A second network compares the original marks in these regions with the actual outgoing glyphs. The matcher was trained against printed spellings and given a character prediction task using a regular simplex. No transcription of a proposed region is needed at inference. The new score combines visual similarity, detector confidence and the first map. A returned word is one anonymous image in the same alphabet of transferable packets. A new question can use it again.

The writer completed all 1,584 replies and spelled 1,296 exactly. A location counts if its intersection with the annotation covers at least half the union. Joint credit requires both conditions. All rows below have **identical written answers**. The new rows use the same proposals, including marks too small for a single cell on the original page grid.

| What guides the choice | Locations | Both | Mean overlap |
|---|---:|---:|---:|
| Original patch classifier | 581 | 523 | .381 |
| Original median edges | 935 | 840 | .504 |
| Original absolute regression | 970 | 853 | .510 |
| Detector confidence | 390 | 343 | .210 |
| Map and an answer to another question | 742 | 639 | .414 |
| Map | 1,279 | 1,106 | .683 |
| Answer glyphs | 1,248 | 1,164 | .658 |
| Map and answer glyphs | **1,316** | **1,190** | **.699** |

The change from 840 to 1,190 joint successes amounts to 385 gains and 35 losses, or 22.10 percentage points (95% interval 19.73 to 24.45). Against the stronger absolute regression the gain was 21.28 points (19.00 to 23.56). Paired intervals resample whole photographs 10,000 times, with fixed weights and answers.

How much came from seeing the reply again? **Against Map**, which already sees the same new proposals, adding the issued marks gained 88 joint successes and lost four. The net gain was 5.30 points (4.1 to 6.5). For location alone, 100 gains and 63 losses gave 2.34 points (0.70 to 3.96). Replacing those marks with the answer to an exchanged question cost 551 joint successes on balance. Adding the map to the answer alone also raised location accuracy, by 4.29 points (3.14 to 5.49). When the original question itself was exchanged, only 368 proposed regions still met the overlap criterion on the original request, with 218 joint hits.

## Which questions remain hard?

| Stratum | Questions | Proposal covers target | Correct spelling | Both with original median edges | Both with new reader |
|---|---:|---:|---:|---:|---:|
| At least five words on the page and answer absent from question | 1,159 | 1,069 | 926 | 570 | 843 |
| Target shorter than one original grid row | 608 | 564 | 493 | 251 | 445 |
| Word absent from detector and matcher training labels | 247 | 225 | 190 | 116 | 170 |

The strata overlap. Prior exposure of the 8B backbone is unknown. On 159 photographs with a disjoint pair of targets the new reader found **both locations on 102** and reversed neither pair. The original median edges got both on 60. Map alone got 103. The overall gain does not imply a gain on every subset.

A proposal covered the target on 1,472 questions, including 1,214 with correct spelling. With a correct spelling, 106 locations missed, including 82 where no candidate could earn credit. Among the 288 incorrect spellings, 126 locations still succeeded. The new reader always proposes a crop. A confident wrong answer can recall a similar, unrelated mark. Spelling and evidence must remain separately visible.

A separate **known-word search** gave the matcher the actual majority spelling without the map. It located 1,401 targets, including 215 of 247 unseen in the visual training labels. That query contains the answer. It measures search, and earns no question-answering credit.

## Try it

Install the [listed fonts](../local-illustrations/usage.md). Choose a new directory for each result. These commands use the files from a single revision.

```sh
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git eye
cd eye
git show HEAD:find-print-files.txt | git sparse-checkout set --no-cone --stdin
git checkout
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reader.txt
photo=evidence/stream-v1/printed-address/sources
```

### Find a mark on a CPU

```sh
python -m equisymbol.find_print --find --page "$photo/mercer.jpg" --text MERCER --out located
python -m equisymbol.find_print --find --page "$photo/mercer.jpg" --glyphs located/word.eqg --out matched
```

This runs only the two visual networks. A user can supply an uncoded shape with `--image` or `--glyphs`. Both commands always choose one region. Use a short, isolated mark or word as a search query and check the resulting `word.png`.

### Ask a question on a GPU

Use the [verified 8B checkpoint](../shared-reader/) on a 24 GB GPU for answering. Omit `--download` if installed. The program runs the language reader once, then matches the glyphs it issued against the source.

```sh
python -m equisymbol.setup_sightline --download
python -m equisymbol.find_print --page "$photo/station.jpg" \
  --text 'Which exit letter is shown for Li Yuen Street (East & West)?' --out exit
python -m equisymbol.find_print --page exit/word.eqg --text 'What letter is shown?' --out letter
```

The first call keeps the writer's `answer.eqg`, the matcher's `stimulus.png` when present, the original `word.eqg` and its `word.png`. Open `reply.json` for the bounds and alternatives. Re-entering the crop asks the model to read it afresh. On the public Mercer Street example this produced MERCER. All 29 public executions preserved the first location, question picture and answer record. An in-memory comparison in [the original receipt](product.json) reports zero matching answers because Python compares tuples with lists read from JSON. A [separate replay](wire.json) reproduces the discrepancy and verifies every field in all 29 serialised answers, including the original and visible glyph fingerprints.

## Learning and cost

We trained on [21,749 training photos](source.json) and excluded development images by ID and decoded pixels. There were 714,770 annotated word crops with 150,000 normalised labels. The [detector](detector.json) has 7,829,093 parameters and completed 32,640 updates in 1,598 s. The [matcher](matcher.json) has 5,271,429 and completed 38,304 updates in 1,326 s. Together they used about 877 kJ of whole-board energy on one RTX 4090 D. Training fits one core and the 20 GiB host limit. The [preflight note](preflight-note.md) identifies the failed graph capture. Only the subsequent eager fits supply weights.

The question-answering system uses **8,796,500,405 parameters** including the visual backbone and location head. Median index time on the evaluation photographs was 28.0 ms. Embedding the outgoing strip took 2.56 ms and calculating all matched rankings took 2.30 ms, medians measured separately. Those times exclude the original writing pass. The 29 serial public readings took 34.49 s in total after loading. The enclosing GPU session also includes verification, additional searches, file output and re-entry. It took 111.59 s, with peak allocated GPU memory of 17.92 GB. The direct search has no generative reader. Its 13,100,522 learned parameters solve a different problem.

[Emission](emit.json) · [Pixel verification](seal.json) · [Direct search](named.json) · [All scores](result.json) · [Recount of 26,928 results and 38 intervals](recount.json) · [Code](../../../equisymbol/find_print.py)

## 中文

问题可以用文字、字形流或图像输入。问答模式先写出答案，再把答案的字形当作视觉线索，回到照片中查找原字。用上面的港铁站照片试一次。

```sh
python -m equisymbol.find_print --page "$photo/station.jpg" \
  --text '前往利源東／西街的出口是哪個英文字母？' --out hk
```

打开 `hk/word.png` 查看原图中的字形，或把 `hk/word.eqg` 交给下一轮。已知要找哪个词时，加上 `--find` 可在 CPU 上搜索。即使图上没有目标，程序也会给出一个候选位置。遇到号码、地名和出口信息，请核对原图。
