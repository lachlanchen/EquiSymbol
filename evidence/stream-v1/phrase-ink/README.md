# Writing glyphs in groups

The 4B writer raised the number of complete translations on 32 document openings from five to thirteen in one masked rereading. Its small parameter update helped the writer keep numbers on short sentences, but **reduced agreement with the translator's wording on both typeset tests**. The writer missed one of the twelve conditions for replacing the current system.

[Design](protocol.md) · [Training](training.md) · [Proof](geometry.md) · [All scores](score.json) · [Independent calculation](audit.json) · [Desk checks](browser.json)

## Why the unit of writing matters

We kept the input camera and the 8,286 printable glyphs. Instead of feeding the network each mark separately, we let it predict a group of one to sixteen marks. Each action draws a strip of cells. The pixel addresses of the strip determine what goes back to the model. A separate record keeps its boundaries. Reopening the whole strip without that record can recover its visible content but not always the sequence of decisions.

The starting network was [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554). For output we admitted 120,191 complete ordinary runs, 717 composed singleton glyphs and stop. On input the body receives addresses derived from recognized marks. Unrecognized English input marks have a shared reading and keep their original image in the saved source. The body does not observe those image differences. The optical contribution and the pretrained language knowledge are distinct.

[Parameter accounting](fit.json) gives 3,946,300,416 active parameters including the 1,474,560 adjustable ones. The supplied tied text model has 4,022,468,096 parameters. We verified all three source shards. The index describes 655,360 more bytes than the stored tensors. The [loader](../../../equisymbol/phrase_ink/restore.py) checks both counts. Training only the smaller set reduces optimizer storage. The inference cost still includes the large model.

## Calibration versus actual translation

One pass on an RTX 4090 D took 230.7 seconds for 937 updates and 492,641 target decisions. We used 8,192 English–Chinese pairs each from News Commentary, TED2020 and OPUS-100. The 1,327 calibration lines had lower loss with the update, 1.829 versus 5.411 nats per designated run including stops. On 128 calibration inputs, taking the strongest complete run gave 0.3482 chrF2. Summing the scores of all runs that begin with the same next mark and proceeding down the winning branch gave 0.3446. These choices fixed the adapted run decoder before evaluation.

| Pictured source | Earlier 65M | Full 542M | Frozen run | Frozen mark | Adapted run | Adapted mark |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WMT24++ print, 329 items | .1997 | .2123 | .3287 | .3265 | .2965 | .3006 |
| WMT24++ screens, 43 regions | .1895 | .1952 | .2680 | .2636 | .2598 | .2647 |
| WMT25, 87 documents | .2173 | .2216 | .2715 | .2719 | .2474 | .2493 |

The columns give mean chrF2 computed at each character order before averaging. All three panels were reused from [the previous trial](../following-ink/). Scores on the document panel use all 1,103 sections reassembled by document. The adapted run decoder stopped naturally with nonempty replies on 1,087 sections. The frozen run decoder did so on 1,101. The adopted comparison threshold was .25 on both typeset panels. We keep .2474 as a failure and leave the stronger frozen result as a control. We cannot isolate scale from changes in pretraining, instruction handling and grouping.

Against the previous full writer the selected method gained .0843 on print (95% paired interval .0618 to .1076), .0645 on screen regions (.0202 to .1119) and .0258 on documents (.0158 to .0358). Against the frozen run model it **lost** .0322 on print (.0156 to .0484) and .0241 on documents (.0163 to .0319). The two typeset intervals for changing the adapted model from runs to marks both include zero. The intervals resample original documents 10,000 times. Pretraining exposure is unknown.

The selected model preserved every digit sequence on 56 of 57 eligible print items, compared with 28 for the previous full writer and 51 for the frozen run model. On documents with unchanged reference digits the three counts were 7, 9 and 9 of 13. Keeping the numbers on short lines did not solve the problem on long texts.

## Reading for meaning

A bilingual model investigator read 64 masked replies without references. On the first sections of the same 32 documents, the selected method gave 13 whole, 18 partial and one missed translation. The prior full writer had five whole, 24 partial and three missed. The earlier review gave that same control six whole. These separate readings illustrate grading variability. The investigator had seen the material and earlier outputs. There was no independent human reading. Errors included changed ages and frequencies, dropped locations and attribution, and overly literal idioms.

[Verification](verification.json) and an [independent recount](audit.json) checked 6,124 replies, 4,842 distinct saved packets and 697,216 cells counting both layers. All 30 paired comparisons were recalculated. The [method](../ink-translation/evaluation.md) keeps reference translations, WMT source wording and model replies private. The training and camera software use local weights.


## Local use

On the training workstation, run `tools/ilm-draft` to open the experimental [desk](examples/desktop-writer.png). The models and inference stay on the machine. The command requires the local weights, a CUDA device and the visual reader. For one answer, use a new output directory.

```sh
tools/ilm-draft --text 'The reading group meets at the library on Tuesday.' --out my-draft
```

For a page or glyphs, use `--file` with a scan, EQG or EQR instead. For an intervention, `--replace INDEX=FILE.eqr` addresses a zero-based writing decision. One decision can cover several cells. The new packet supplies the replacement mark. Everything after it comes from a new continuation.

[An English picture](../../../equisymbol/ink_translation/ui/group.png) gave the same reply as typed text, reader IDs, glyphs and a saved reading. The [Chinese reply](examples/desktop-reply.png) reopens as a [paired stream](examples/desktop-translation.eqr). Two Chinese questions then selected [格林街图书馆](examples/desktop-follow1.eqr) and [城市博物馆](examples/desktop-follow2.eqr). On the [train notice](examples/desktop-train.png), replacing 8 with 9 in the draft changed both the following distribution and the wording later in the [new reply](examples/phone-edit.png). The edit was supplied by the investigator. The original could be restored exactly.

The [browser test](application.md) recorded 24 outcomes on each of two viewport sizes with no remote requests. These are authored examples. The updated camera returned different input packets on all twelve benchmark replays. The reply and stop matched on three of four print examples, two of four screen regions and three of four document openings. None of the twelve qualifies for transfer of a complete end-to-end score. Check specific details against the page before using any draft.
