# Answering a pictured question with the original ink

[Install the public edition](../unavailable-forms/) · [Model](../../../equisymbol/visual_dialogue/visual_quotation.py) · [Design](protocol.md) · [Mathematics](theory.md) · [Results](result.json)

A reader opening a character dictionary may have to return a mark outside its alphabet. When the answer is a quotation, it can learn where the mark is and pass on the original ink. This reader uses **3,083,702 neural parameters** to find the title and choose a row. A photograph of the question adds 16,205 for page layout. The dictionary, fonts, printed templates and glyph codec are separate assets.

## Which part of the improvement came from writing?

Two questions referred to different facts about each entry, one in English and one in Chinese. Both were shown in two presentations. One presentation began as typed input and the other as damaged print. The small reader saw both as pixels. Each complete answer required the correct entry and field, original answer ink and, for written fields, the correct wording. The earlier general writer could also receive credit for the wording without the original ink. Applying the earlier wording rule to our answers left both totals unchanged.

| Reader on the [earlier 128 entries](../consultation/) | Single requests /512 | Both questions in one presentation /256 | All four /128 |
|---|---:|---:|---:|
| Complete page and general writer | 356 | 134 | 51 |
| Selected row and general writer | 332 | 117 | 43 |
| Original opening, visual quotation | **447** | **198** | **83** |
| Independent compact reader | 433 | 183 | 79 |
| Compact reader given the right page | 464 | 209 | 92 |

With all 493 correct openings, eight errors and eleven abstentions carried over, changing how the answer was returned gained 114 complete replies and lost 23. The paired difference was +17.8 percentage points (95% interval +12.5 to +23.2). Replacing the opening reader as well gave a net gain of **77** (+15.0 points, +9.0 to +21.3). On both questions together the independent reader gained 74 pairs and lost 25 (+19.1 points, +10.5 to +28.1). We resampled entries within collection, carrying all four readings together. Claims here concern returning one requested field from a structured book. Page contents are available at inference. This comparison cannot measure free explanation or general conversation.

## Where the smaller reader fails

[Further entries](panel.json) comprised 64 Chinese headings with two historical drawings each, and 64 English headings across affixes, roots, composition, word history and book entries. No borrowing entry qualified. We excluded earlier entry families and reused historical drawings. These questions use the same edition, field system and typography. The entry names, questions, answer pixels and grades by entry remain local.

| Collection and presentation | Correct replies /128 | Both /64 | Both given the correct page /64 |
|---|---:|---:|---:|
| Chinese forms, typed | 71 | 17 | 33 |
| Chinese forms, damaged | 81 | 25 | 45 |
| English entries, typed | 120 | 56 | 56 |
| English entries, damaged | 121 | 57 | 57 |

We required both answers on at least 32 of the 64 entries in **each** row, with a positive lower limit against exchanging the questions. English entries passed. Chinese forms missed both count thresholds. The [title audit](titles.json) isolates one failure across the 256 requests for drawings. The reader opened the right page on all 128 Chinese requests but only 58 English ones. In all 70 English errors it chose a run of letters instead of the character. Supplying the right page recovered 51 complete replies. Even then, 53 of the 256 requests still failed.

Exchanging the two questions at fixed entries gave 18 individual successes and no pairs out of 256 on the further set. Rotating complete rows retained the correct-page totals. Changing the payloads alone checked a different property. The control used two unfamiliar marks to code the addresses of the fields. All [1,024 codes](seal.json) followed the same selected positions through 3,112 binary substitutions. Under the assumptions in the [Lean argument](../../../research/formal/VisualQuotation.lean), commuting with every binary recoding forces a fixed projection. The finite check tests the implementation. A reader can pass it while consistently choosing the wrong field.

## Which parts are learned?

A [title model](method.md) estimates where one run of marks begins and ends. Decoding it as an interval instead of taking each positive mark separately added 45 correct replies on the earlier set and seven on the further set, with no losses. This is a comparison under identical learned weights. A [frozen second network](../visual-evidence-selection/) matches the whole question to images of the captions on the opened page. The reply is the unmodified rectangle at its chosen address, stored in a glyph packet and rendered as a PNG. It can be read without assigning a character code to the drawing.

[Training](fit.json) the 1,712,478-parameter locator took 15,360 updates over 49,152 training pictures, 983,040 presentations in all. The run took 480.4 seconds on one RTX 4090 D, peaked at 4.48 GiB allocated and measured 142.9 kJ across the board. This excludes the earlier selector and page detector fits and the cost of building the printed templates. The [local book](../shelf/) uses a 212,910,080-byte index, 110,539,648-byte image file and 70,834,708 bytes of working shape arrays. [CPU replay](service.json) matched all 1,024 replies and 20 separate command invocations. With the book open, reading from prepared question pixels through encoding took 82.3 ms at the median and 117.6 ms at the 95th percentile on one core. Fresh processes took 1.84–6.92 seconds. No language model runs in the compact path. These timings concern a specialised lookup.

## How much smaller is the network?

An [independent count of the parameter arrays](capacity.json) gives 3,099,907 parameters including the page detector, versus 2,133,774,157 for the earlier [adapted Qwen3-VL-2B writer](../consultation/free.json) alone. That is **688 times as many parameters in the earlier writer**. This lower bound leaves out its additional title machinery and counts its tied token table once. The detectors use identical weights. The parameter files occupy 12,452,948 and 4,280,127,092 bytes respectively, with different numerical precisions. The [counter](../../../research/visual_quotation/capacity.py) checks file digests, tensor extents and offsets, and separates running statistics and counters from parameters.

The smaller system moves the content of each answer into the book. Both readers can consult that book. The compact reader has direct access to the fields as structured images, whereas the earlier writer had to read and write the value. The difference in size does not estimate a speedup, a reduction in total storage or the cost of training a general language model.

## Try a different book

After [installation](../unavailable-forms/) a local JSON file can supply a small book. Each title maps to an ordered list of one to nine rows. A row has a `label` and either `text` or `image`. Image paths resolve inside the folder containing the JSON file. A drawing may be unfamiliar. A new caption, language or layout may also be misread. The supplied data make this a lookup task.

```sh
python -m equisymbol.quote_visually --book library.json --image question.png --out run
```

Inspect `run/question.png`, the returned page when available, the coordinates and caption scores in `run/result.json` and the emitted `answer.eqg` and `answer.png`. The reader will choose among present fields even when the requested one is missing. The [public form reader](../unavailable-forms/) measures that risk in an edition with a known caption inventory.

[Preparation](prepare.json) · [Emissions](emit.json) · [Independent recount of 5,632 decisions and 162 intervals](recount.json) · [Title audit code](../../../research/visual_quotation/titles.py)
