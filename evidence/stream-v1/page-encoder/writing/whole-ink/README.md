# What can a small writer gain from whole glyphs?

Choosing a complete printed shape helped the model return the right historical forms in order. The gain carried over to replies that also required a name, pronunciation and natural end. It did little for ordinary reading and left a large gap in translation.

![Original output when Lee placed the photograph in the album](interface/examples/en-swapped/bare/answer-000.png)

The PNG above is the model's own answer to one of [four demonstrations](interface/). Changing the two people back gives [this error](interface/examples/en-intact/bare/answer-000.png). These four examples have a different purpose from the following benchmark.

## What changed

The [earlier pens](../reciprocal/) generate shades at single-glyph actions. Here a 50,688-parameter head chooses a complete picture. Direct choices and groups of different sizes receive the [same prior mass per distinct mark](geometry.md) at equal logits. Within each choice set, centred simplex vertices are equidistant. Geometry alone does not save weights. Sharing an output map between branches does. The system can still select and return stretches of the original input with no character name.

* [Representation](atlas.json). 37,951 labels give 37,729 different pictures. Each has 256 shades stored as bytes. The pictures occupy 9,658,624 bytes before metadata. There are 214 pictures with several labels. A unique visual match cannot resolve them.
* [Training](training.md). Each pen saw 34,164,584 presentations, including repeats, and 2,004,016,578 supervised decisions. The new model took 165,707 updates on two RTX 4090 D cards. Its 544,774 learned parameters exclude the stored pictures and optional 460,117-parameter spelling reader. No Qwen model predicts its answers.
* [Evaluation](generation/freeze.json). Each writer produced 15,280 replies including control layouts. We recorded all visible answers and stops before [reading](generation/interpretation.json) or [scoring](result.json) them. The panels have been used in earlier experiments. This comparison can diagnose a change on the same examples. It cannot measure transfer to fresh subject matter.

## Free replies

| System | English MLQA | Chinese MLQA | English XQuAD | Chinese XQuAD | Two pictures | Complete illustrated answer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier assistant | 233 | 108 | 595 | 402 | 950 | 950 |
| Larger visual writer | 305 | 81 | 744 | 334 | 941 | 572 |
| Independent pen | 68 | 8 | 201 | 53 | 144 | 40 |
| Tied pen | 66 | 13 | 197 | 43 | 61 | 21 |
| Whole glyphs | 64 | 7 | 192 | 43 | 235 | 116 |
| Requests | 512 | 512 | 1,190 | 1,190 | 1,024 | 1,024 |

Reading questions require an exact answer. The last two columns concern the same requests with the original illustrated article supplied. They require the two requested pictures in order, then all the other requested fields as well. The small writers share the same frozen spelling reader in this table. Using only unique exact print matches on whole-glyph replies gives the same six totals.

The whole-glyph writer gained 107 complete illustrated answers over the tied pen and lost 12. The gain was 9.28 percentage points, with a paired 95% interval of 7.13 to 11.52, resampling the 256 subjects 10,000 times. Even with this gain, the model missed 908 complete answers.

## Can translations distinguish two reference texts?

A translation that runs to the limit receives zero. We average chrF2 on the unit scale over all 128 requests in each direction. For the exchange control we compared each unchanged output with the next reference translation in its corpus and direction, wrapping at the end.

| Into | Valid endings | Original | Exchanged | Paired change, original minus exchanged | Earlier assistant |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 19 | 0.0204 | 0.0171 | +0.0033 [−0.0012, +0.0085] | 0.5464 |
| Chinese | 104 | 0.0236 | 0.0167 | +0.0069 [+0.0034, +0.0104] | 0.2510 |

In all, 126 of 256 translations showed periodic repetition when measured on the physical stream. In 97 it extended into the suffix. A clean printed shape does not prevent loops. The exact-match spelling rule lowers the pooled score from 0.0220 to 0.0164. The earlier assistant scored 0.3987.

The [criteria](design.md) required at least 90% valid endings and a positive lower bound against exchanged references in **each** direction. Both requirements failed. The small writer remains an experimental option. The gains do not support replacing the earlier assistant.

A [separate recount](recount.json) read all 15,280 saved grades, recomputed 3,804 aggregate entries and reproduced 57 paired intervals for translation and illustrated answers. It did not repeat generation or assign new grades.

[Complete tables, language controls and paired intervals](result.json) · [Controller and output](../../../../../radial/stream_whole_ink.py) · [Saved examples and commands](interface/)
