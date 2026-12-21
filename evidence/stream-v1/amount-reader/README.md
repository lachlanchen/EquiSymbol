# Reading five amounts and showing their locations

[Weights](../../../models/glyph-stream/amount-reader) · [Reader](../../../equisymbol/visual_dialogue/receipts.py) · [CLI](../../../equisymbol/read_amounts.py) · [Protocol](protocol.md) · [Full scores and intervals](grade.json) · [Independent recount](recount.json)

A 6,065,637-parameter reader takes an entire receipt photograph. It looks for 24 numeric regions, reads their marks and assigns five fields. Ask for the subtotal, tax, total, cash and change together. Each selected location comes back as a lossless image packet alongside the predicted glyphs. The reader can leave a field empty. Inspect the witness before using an amount. The reader sometimes omits a printed value, changes punctuation or attaches a value to the wrong field.

```sh
python -m equisymbol.read_amounts receipt.jpg --out reading
```

Run from the [repository root](../../../) with the [reader environment](../../../requirements-reader.txt). Use an unused directory. The default uses CPU. Add `--device 0` on CUDA. The [file list](../../../amount-reader-files.txt) includes the shared reader utilities and four weight files. The command loads three networks. It needs no pretrained language model, numerical reconciliation, external OCR or prompt. The default is the experimental joint rule. `--condition independent` runs the unconstrained fit. `--condition constrained` changes only the final decision of that fit.

The fields include the site index and status. Site zero denotes absence. A question mark in the output represents that decision. A selected but unreadable crop counts as incomplete. The output directory contains EQG packets and display PNGs for available readings and their witnesses. The command checks the witness against the original photograph. These files can contain private information.

## One hundred receipts per split

The input is from [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2/tree/7f0115a4b758a71d6473b8d085751692da2fef98), Park and colleagues at NAVER, [CC BY 4.0](https://github.com/clovaai/cord). All 800 training rows were retained, including two repeated images. No identical decoded pixels crossed splits. The 100 validation and 100 test images appeared in prior work. Both models' outputs were [frozen](seal.json) before this comparison opened the target fields. The general reader uses Qwen3-VL-8B-Instruct with glyph feedback. Its pretraining exposure is unknown. The specialist received direct supervision from these five field categories and annotated locations. The general reader received the [same five field names in language](protocol.md).

| Reader | Validation complete | Exact / 500 | Present / 340 | Test complete | Exact / 500 | Present / 326 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint | 77 | 462 | 309 | 68 | 442 | 285 |
| Independent | 75 | 461 | 309 | 67 | 447 | 286 |
| Independent with exclusion at decoding | 75 | 460 | 308 | 67 | 447 | 286 |
| 8B, one form | 34 | 407 | 302 | 42 | 404 | 296 |
| 8B, five questions | 32 | 415 | 295 | 44 | 420 | 286 |

Complete means all five fields, including every correctly reported absence. Literal comparison preserves signs and punctuation. The present denominator includes four test entries without one resolved target. All methods incur errors there. The difference in complete test forms between Joint and the one-request 8B model was +26 percentage points (paired 95% interval +13 to +38). Among present test fields the difference was −3.37 points (−8.00 to +1.51). The lower limit misses the predeclared −2 point tolerance. Against Independent the field difference was −1.0 point (−2.8 to +0.6). Joint training did not establish a gain.

## Which part failed?

On test, 37 receipts have matching values in different fields. Joint got the position right on 295 fields at intersection over union of at least 0.5 and both position and text on 283. Two further exact readings came from another location. The rule addresses a real ambiguity, but the independent test reader never reused a site. Requiring distinct sites rarely changed the output.

The [post hoc breakdown](diagnosis.json) shows that on 305 of 322 uniquely labelled present fields at least one of the 24 proposed regions both overlapped the correct box sufficiently and read it exactly. Joint missed 20 of those recoverable values. Across all 41 present-field misses, four labels were unresolved, three had no sufficiently overlapping proposal, 18 were declared absent despite an available location, four used another site and 12 misread the correct site. Nine of the last 12 differed only in punctuation. Among 174 absent fields Joint supplied 17 spurious readings. Changing the threshold for absence risks exchanging one kind of error for the other.

## Cost on a single RTX 4090 D

Warm totals include decoding each original image, inference and forming all answers. Each reader works on one image at a time. The counter excludes loading weights, reading input files from disk and saving the audit. Model load across the three small conditions took 0.40 s. The general reader loaded in 29.51 s.

| Reader | Validation seconds | Test seconds | Test time divided by Joint, 95% paired interval |
| --- | ---: | ---: | ---: |
| Joint | 4.803 | 4.605 | 1 |
| 8B, one form | 147.197 | 149.104 | 32.38 (26.94–39.76) |
| 8B, five questions | 155.757 | 157.032 | 34.10 (28.42–41.92) |

Original image decoding took 3.525 of the 4.605 test seconds. The [small](emit-small.json) and [general](emit-general.json) runs peaked at 148,384,768 and 18,373,933,056 allocated CUDA bytes. The latter includes 8,771,167,878 parameters. The full-board counters cover different numbers of conditions and include setup. They cannot price individual answers. The study establishes neither equal quality on present fields nor a hundredfold speed gain. Its scope is this fixed form.

[Training](training.md) uses 8,890 labelled numbers, 32,768 additional rendered strips and an EquiSymbol projection of the pen's logits. The [finite binding calculation](states.md) and [Lean source](../../../research/formal/AmountReader.lean) give the law for combining site and vacancy evidence. The [checked declarations](proof.json) concern the probability model. Whether it improves the reading is an empirical question. The private archive preserves the readings and the images. The [score code](../../../research/amount_reader/grade.py), [error analysis](../../../research/amount_reader/diagnosis.py) and aggregate results contain no individual receipt amounts.
