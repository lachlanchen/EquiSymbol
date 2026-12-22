# Writing four missing Chinese characters

[Experiment](protocol.md) · [Learning rule](method.md) · [Proof](theory.md) · [Reader](../../../models/glyph-stream/writing-phrases/) · [Examples](examples/)

In the first typeface, training raised exact choices out of ten from 16.1% to 55.6% on Development and from 17.2% to 44.8% on Out. **Writing without a menu was much harder.** The model returned exactly 13.3% and 6.4% of missing strips. A conventional classifier on the same hidden states wrote 16.4% and 8.3% correctly.

Type a sentence with four consecutive hollow squares or supply a picture of the same line. The model estimates the missing phrase from up to 30 printed marks on each side. It puts four drawings back into the line and keeps the surrounding glyphs. The same decision can be tested against an optional bank of choices. Input, answer and proposed drawings are preserved as pictures and as reusable glyph streams.

```sh
python -m equisymbol.write_phrase --model models/glyph-stream/writing-phrases \
   --text "做人要□□□□，说到做到。" --out promise
```

## What was learned

The reader shares two sweeps of the printed sentence. The first reaches the gap from the left, the other from the right. They predict a point on a sphere. Each complete string of four glyphs also has a point on that sphere, computed by the same eye that sees the incoming marks. Their dot product supplies a score for the string. This applies the idea of [predicting a representation of a hidden region](https://arxiv.org/abs/2301.08243) to a gap in a line. The implementation learns both maps with discrimination over a finite target inventory. It does not require a vector parameter for every expression.

We trained this head together with a conventional word table and four single-character predictions. A learned gate mixes the image prediction with the product of the four distributions. Every training expression belongs to the word inventory. This can encourage the gate to rely almost entirely on that inventory.

An [exact search](theory.md) considers every bank entry plus the best independent prediction. The independent product attains its maximum by taking a maximum at each site. Every expression outside the inventory has only that route. Inside it, both routes must be added. The result includes the effect of the finite alphabet, a symbol for a missing reading and ties.

Of 577,157 training gaps, the source and completion checks excluded whole groups containing 23,461. The single [training run](fit.json) started from the [existing visual reader](../surprising-ink/), made 17,304 updates on 553,696 gaps in twelve alternating passes and spent 1,555.1 seconds in training on one RTX 4090 D. The board counter increased by 465 kJ. Neither number includes the earlier pretraining or the evaluation. The original print bank extends the 8,192 classes by 58 marks per face, covering all 3,847 training expressions without a physical collision. The [materials](material.json) list the exclusions and assets.

We stored all [free answers](free.json) for the pretrained eye, the transferred independent writer, the table, the shared image head and the mixture. We read all 119,069 distinct images back, checked every glyph against its stored address and checked every spelling in the [507,150 decisions](frozen.json) before producing the [choices](choices.json). These are comparisons between heads trained in one shared model. The frozen baseline retained its own weights. Matching the output strip requires all four printed marks to agree in order. A spelling on its own earns no credit for this measure.

The ChID Development and Out collections contain 23,011 and 27,704 gaps in 3,218 and 3,754 groups. Both collections were used in the [earlier candidate study](../idiom-paths/). They are repeated development diagnostics. The independent Test collection was left closed. We used 10,000 paired resamples of whole groups per split, weighting gaps equally. Intervals describe variation across groups conditional on this run. They cannot establish robustness to a different training seed.

## Complete answers

| Split | Font | Gaps | Four independent | Word table | Image binding | Mixture | Exchanged | Bridge of 10 | Mixture of 10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | Sans | 23,011 | 1,069 | 3,770 | 3,058 | 3,059 | 106 | 3,711 | 12,802 |
| Development | Serif | 23,011 | 1,123 | 3,830 | 3,608 | 3,608 | 120 | 3,724 | 13,590 |
| Out | Sans | 27,704 | 482 | 2,308 | 1,773 | 1,773 | 88 | 4,754 | 12,404 |
| Out | Serif | 27,704 | 508 | 2,358 | 2,106 | 2,106 | 94 | 4,809 | 13,215 |

The first five predictions after the denominator are written before the options are shown. Exchanged uses the mixture reading of the next gap in the same group. The last two columns require a choice among the ten printed alternatives. The earlier frozen reader got **zero** complete four-mark strips in the all-open condition. No free method completed every gap of even one group.

* **Choice among ten.** Gains over the earlier Bridge choices were 39.51, 42.88, 27.61 and 30.34 percentage points in table order. Lower 95% limits were 38.79, 42.13, 26.93 and 29.63 points. Against the equally trained table the outcome depended on print. The table got 13,359, 13,566, 12,775 and 12,830 choices right. On the four panels Mixture completed all choices in 66, 103, 12 and 24 groups.
* **Context.** Free Mixture gained 8.65, 10.80, 4.66 and 5.77 points of whole-strip accuracy over independent predictions, with positive lower limits. It also helped relative to the exchanged replies. The complete joint criterion failed. On Out sans the four-mark writer returned 8,649 correct positions against 8,846 from the independent decisions, a difference of −0.18 points (−0.42 to 0.06).
* **Parameter count.** The image head uses 255,296 parameters against 1,481,095 in the table. Its free accuracy trailed the table on all four panels. Development sans lost 3.09 points (2.72 to 3.46). The proposed two-point tolerance failed there and on Out sans. This is a reduction in head size with a cost in performance.
* **Novelty.** The independent part of the mixture received 0.016–0.035% of the probability on average. It changed 12 decisions in the four panels combined and added one complete reply. None of the 11 new strips it returned was correct. Only two Development gaps and five Out gaps called for a phrase outside the training inventory. There is little power to assess generalisation to new phrases.
* **Exposure.** Excluding earlier detected pretraining matches left 3,051/22,959 and 1,751/27,440 free successes in sans, and 3,599 and 2,080 in serif. Direct checks cannot exclude shared wording outside the windows, a shared story or a repeated phrase.

The [results](result.json) give each comparison and the [independent replay](recount.json) reproduces all 52 intervals. Only the secondary multiple-choice claim passed all its criteria. The reader is an experimental tool for studying a proposed completion.

## Testing the program

[![An answer about two benefits of cycling](examples/05/text/free/answer.png)](examples/05/text/free/answer.eqg)

The first typed success was the fifth request. Exercise and a saving on fares are two benefits of riding to work. The phrase 一举两得 fits. Here are the first typed failure, about a loan, and the same question with ten alternatives.

[![The model writes that the loan left the factory unsure whether to laugh or cry](examples/01/text/free/answer.png)](examples/01/text/free/answer.eqg)
[![From ten options the model chooses timely help](examples/01/text/offered/answer.png)](examples/01/text/offered/answer.eqg)

All ten main gaps were located on each input route. Two free answers were correct from typing, tokens, ordered glyphs and ordinary sans serif images. One was correct in the serif images. All five routes selected six from the bank of ten. Two intended expressions lay outside the training bank, and several examples admit other sensible completions. On [keeping a promise](examples/11/) the reader gave the intended answer only with options. For the [missing character in the museum sentence](examples/12/) it returned a colon. These checks were written for installation and were separate from the competition.

The [portable export](portable.json) reproduced all 1,198 files of the original [program check](service.json). The verifier initially failed because it omitted the field recording whether the requested phrase appeared in training. The release recomputes that field from the inventory. The table-free model has 18,170,177 parameters against 19,651,272 with the table. Both keep 58,388,480 bytes of encoded representations at run time. The median of five warm passes through the first ten typed checks on one CPU was 424 ms without the comparison table and 411 ms with it. Removing the table saved weights but gave no measured speed advantage.

[Source release](edition.json) · [ChID study](https://aclanthology.org/P19-1075/) · [Input collection](https://huggingface.co/datasets/thu-coai/chid/tree/47ad8022d369233bea2f4a8112268f9a9a039a43/competition) · [Training program](../../../research/writing_phrases/) · [Visual likelihood](../../../equisymbol/visual_dialogue/phrase_writer.py)
