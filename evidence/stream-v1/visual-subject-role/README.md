# Finding the character a question is about

[Questions and experimental design](protocol.md) · [How roles interact](method.md) · [Results and paired intervals](result.json) · [Independent recount](recount.json) · [All ten illustrated requests](examples.md)

On the pictured request “不是水，我想看木的演變，從早到晚。”, the old optical reader selected 不. A new reader chose 木 and returned these [three original drawings](examples/group/wood/reply.json) in order. Click through to the source details for the individual images.

[![Original request about wood](examples/group/wood/question.png)](examples/group/wood/question.png)

[![Glyphs returned for wood](examples/group/wood/answer.png)](examples/group/wood/answer.eqg)

The next example shows a limit. “请从晚到早展示日字的历代字形。” asks for 日. The older reader pointed at [到](examples/point/sun/fixation.png). The new one selected [展](examples/group/sun/fixation.png), which has no entry in the illustrated edition. It returned no drawings. We kept that failure and the cases with an incorrect sequence.

## Changing the question

We trained three readers on the [same 49,152 pictures](train.json), grouped into 12,288 sets of four. Local uses a convolutional network. Global adds attention over the whole printed question with horizontal and vertical positions. Group starts at the same weights as Global and increases the cost of hard cases within each set. This last fit was the primary candidate. Each network made 18,432 updates on one RTX 4090 D. The point of interest is learned directly from the page. A fixed optical system compares the selected mark with a font collection. No dictionary search or language model can correct the choice in these scores.

Reader | Natural, both / 583 | Noninitial / 36 | Four English / 128 | Four Chinese / 128 | Earlier singles / 1,024
---|---:|---:|---:|---:|---:
Previous | 406 | 8 | 3 | 0 | 825
Point | 333 | 3 | 1 | 0 | 665
[Local](local.json) | 463 | 8 | 28 | 33 | 814
[Global](global.json) | 466 | 11 | 75 | 64 | 852
[Group](group.json) | 494 | 12 | 52 | 37 | 805

**Natural questions.** One model reviewer [selected](qualification.md) single-character questions in Chinese Language Stack Exchange and DuReader. We required exact recovery in ordinary sans serif and lightly damaged serif type. All 583 qualified requests rendered. They cover 514 different subjects. Group got 138 of 166 Search, 147 of 176 Zhidao and 209 of 241 Stack Exchange questions right. It gained 182 and lost 21 relative to Point, a difference of 27.6 percentage points (95% interval 23.2 to 32.0). On the 397 with several Han characters it recovered 316 against 157. The first Han character in the supplied transcript gives 547 of 583 correct. That shortcut has access to the spelling. Group gained 12 and lost 65 against it. Most naturally collected questions are weak tests of where to look.

We excluded the [evaluation](source.json) targets as variable characters from the new training questions. Of the 989 blocked targets, 105 occur in surrounding text during training. The old training set contained 372 of the 514 natural characters. It shared no complete natural question or raster. Twelve natural subjects occur in the earlier single-character evaluation too. Neither the naturally occurring titles nor the images made from them are redistributed.

**Changing two things independently.** Ask about one place, switch the request to the other place, then repeat with the marks interchanged. All four readings must be correct. Global gained 52 sets and lost five against Local in English, and gained 36 and lost five in Chinese. Paired differences were +36.7 points [27.3, 46.1] and +24.2 [15.6, 33.6]. Group lost 18.0 points relative to Global in English and 21.1 in Chinese. Its benefit on natural questions did not carry over. On the older single-character images its lower confidence limit against Previous was −6.9 points, below the allowed −2. **Group missed the adoption criterion**. Global remains a comparison, and the general application keeps its earlier reader. We resampled characters or pairs 10,000 times with replacement.

A [Lean calculation](../../../research/formal/SubjectRole.lean) gives the exact cost of a location preference and its interactions with the character identity. For example, the effect of changing the question had the correct sign on average in 120 of 128 Chinese sets for Group. Yet 77 of those failed to give the correct ordering in every cell of the comparison. The full four-way margin separates those failures from the change in average preference. The [independent check](recount.json) recovered all 1,280 sets of scores, 16,070 optical decisions and 26 paired intervals from the [frozen outputs](seal.json).

## Local use

```sh
python -m equisymbol.focus_question --pointer group \
  --text '不是水，我想看木的演變，從早到晚。' --out wood
```

Use an unused destination. Alternatives to `--text` are `--image`, `--glyphs` and `--tokens`. See the [installation list](../../../focus-files.txt), [environment](../../../requirements-reader.txt), [optical alphabet](../visible-subject/alphabet.json) and [illustrated edition](../../../docs/forms.html). The local route uses 6,164,606 parameters with Group, including a camera, order predictor and caption reader. The checkout of 311 files occupies 78,895,753 bytes with all three new fits, excluding packages and system fonts. The compressed optical index adds 39,144,878 bytes and expands to 176,165,079 bytes of arrays.

On the [ten fixed examples](product.json), four input forms agreed for all ten cases for each of the two readers. Group chose the right title six times and completed five sequences. Point scored four on both. The median in-memory typed call took 107 ms with Group and 90 ms with Point, including book selection and ordering. From a fresh process with the index already built, Group took 2.46 s for 日 and 2.81 s for 水. These examples were written for demonstration and cannot estimate performance on new language. The output presents attested drawings in a requested order. It does not establish a historical derivation.
