# Which line on the receipt?

[Study design](protocol.md) · [Four fits and their evidence](observations.json) · [Photograph](photograph.md) · [Validation and test](result.json) · [Independent recount](recount.json) · [Run the model](../../../equisymbol/read_receipt.py)

A checkout receipt from South Tangerang prints 13,000 once for the purchase and again for the payment. The new reader returned the first occurrence as the total. The older [Joint](../amount-reader/) left it blank. Both called a 2,000 discount the tax and both missed the printed zero for change. The correct tax on that receipt is 1,387.

Field | Photograph selected by Outside | Glyphs returned | Reading
---|---|---|---
Total | [![13,000 in original type](lawson/outside/total-source.png)](lawson/outside/total-source.eqg) | [![13,000](lawson/outside/total.png)](lawson/outside/total.eqg) | Correct occurrence
Tax | [![Discount of 2,000](lawson/outside/tax-source.png)](lawson/outside/tax-source.eqg) | [![2,000](lawson/outside/tax.png)](lawson/outside/tax.eqg) | Right digits on the wrong line
Cash | None | [![Question mark](lawson/outside/cash.png)](lawson/outside/cash.eqg) | Correctly empty
Change | None | [![Question mark](lawson/outside/change.png)](lawson/outside/change.eqg) | Missed zero

Original photograph © VulcanSphere / Wikimedia Commons, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The photographs in the table are crops of the [original](https://commons.wikimedia.org/wiki/File%3AReceipt_from_Lawson_in_South_Tangerang%2C_Indonesia_with_QRIS_CPM_%282025-09-02%29.jpg). The other images are generated. We chose this receipt and specified the [checks](photograph.md) before training. It was outside the comparison below. We left the definition of subtotal unresolved in this example. See all [five runs](demo.json), including the unused readings.

## Use the reader

```sh
python -m equisymbol.read_receipt receipt.jpg --mode outside --out result
```

Start with a fresh output path. The [installation list](../../../receipt-files.txt) includes the earlier detector and the new weights. CPU is the default. Add `--device 0` for CUDA. Open the answer and source strips together. A question mark denotes a missing value. Check the original page before relying on any result. The reader is specific to five fields and can misread punctuation, omit a value or choose the wrong location.

## Learning with imperfect inputs

Four small detectors each trained on three of four groups of [CORD v2](../amount-reader/source.json) photographs for 6,400 updates. Among 8,890 teaching regions the detector that had seen the picture labelled every one correctly at its annotated detector cell. The detector that had missed the picture got 8,551 correct. A [bound on change of class](transfer.md) certified stability for 8,550. That calculation uses the two observed score vectors. It cannot guarantee accurate readings on new pictures.

We trained two recognizers for 8,000 steps each and two field selectors for 3,600 each. Inside learned on the regions selected on familiar pages. Outside learned on the unfamiliar ones. We kept both training orders fixed. At test time every combination used the original full-training detector, followed by just one recognizer and one selector. The three parts have 6,065,637 parameters in all. The output includes the field decision and, where available, the original pixels and an EquiSymbol spelling.

Methods | Exact /500 | Exact present | Present with location | All five /100
---|---:|---:|---:|---:
Inside | 460, 444 | 307, 284 | 306, 282 | 75, 68
Outside recognizer only | 462, 446 | 309, 286 | 308, 284 | 76, 69
Outside selector only | 463, 449 | 311, 289 | 309, 289 | 77, 70
Outside | 465, 450 | 313, 290 | 311, 290 | 78, 70
Earlier Independent | 461, 447 | 309, 286 | 308, 283 | 75, 67
Earlier Joint | 462, 442 | 309, 285 | 309, 283 | 77, 68
8B one form | 407, 404 | 302, 296 | — | 34, 42
8B five questions | 415, 420 | 295, 286 | — | 32, 44

Each entry gives validation followed by test. The earlier [comparison](../amount-reader/) used these same pages. There were 340 and 326 present fields respectively. A location hit also requires at least half overlap by intersection over union and an exact answer. On this measure Outside gained 15 and lost ten against Inside on validation, then gained 13 and lost five on test. The 95% paired limits on differences in percentage points were [−1.52, 4.64] and [0, 5.40]. Neither lower bound was positive. On test the lower limit against Independent across all fields equalled −2 points, missing the strict margin. Against the single 8B form the lower limit on present fields was −6.54 points. **The accuracy criteria failed.** Results were recounted on all 9,000 decisions and 172 intervals.

## Two different clocks

On one RTX 4090 D the warm Outside test pass took 3.883 seconds, including 2.686 seconds decoding the original images. For the previously timed 8B form the corresponding numbers were 149.104 and 3.751. Starting with compressed files the ratio was 38.40 (95% limits 32.14–46.73). Starting with decoded images it was 121.39 (110.24–133.54). Against five separate questions the two ratios were 40.44 and 127.91. These single-image clocks include constructing answers and exclude model restore, disk I/O and display. The 8B clocks came from separate earlier runs. The systems differ in scope and measured accuracy. The result falls short of a hundredfold gain at matched quality.
