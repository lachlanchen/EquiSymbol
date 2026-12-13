# Returning the part of the page that answers a question

[Design](design.md) · [Training](learning.md) · [Whole pages](camera/) · [Free writing](../reading-layer/transfer/)

The reader chooses a contiguous region of the source. It returns those rectangles, including any marks without a spelling. Two questions about the same paragraph have to recover **two different answers**. The model can receive a typed input, an anonymous sequence of printed glyphs, or a [continuous image](camera/). It can only quote. The separate free-answer control has to produce its own words and stop.

## A visual comparison on real paragraphs

We selected 96 English and 76 Chinese MLQA article families after excluding the older panels, tying translated articles by source question identifiers and requiring two questions with distinct answers. These are newly selected articles from a known evaluation collection. The [reservation](panel.json) and [display checks](surfaces.json) preceded the fit. Each question and its paragraph had three renderings. Native type can be read exactly. In the mixed view a hash of the original family and character selects roughly a third of non-space character types for anonymous printing, irrespective of the answer. In the final view all marks including spaces become anonymous. We used Noto Serif CJK SC Regular for evaluation and other type in training. A printed mark may have more than one possible spelling.

The table gives exact answers followed by articles with both answers correct. Exact extraction requires identical dimensions, colours and alpha channels for the complete answer. Any listed original is acceptable. The typed free control instead needs a correct stopped answer, with a 48-step budget. Neither the extractors nor the free model are given candidate answers.

| Language and view | Joint | Lexical | Optical | Joint, strokes and open matches suppressed | Free |
| --- | ---: | ---: | ---: | ---: | ---: |
| English typed | 87 / 21 | 96 / 25 | 73 / 14 | 41 / 7 | 79 / 17 |
| English mixed | 67 / 11 | 52 / 4 | 65 / 13 | 8 / 0 | — |
| English anonymous print | 58 / 10 | 1 / 0 | 58 / 9 | 0 / 0 | — |
| Chinese typed | 17 / 1 | 20 / 2 | 15 / 1 | 17 / 1 | 29 / 4 |
| Chinese mixed | 9 / 0 | 14 / 2 | 13 / 1 | 3 / 0 | — |
| Chinese anonymous print | 9 / 0 | 0 / 0 | 9 / 0 | 0 / 0 | — |

The joint model combines pooled intensities and frozen language states. Removing pixels when fitting the lexical model also removes access to matches on unidentified marks. The optical model uses the visible intensities and equality of drawings without a pretrained backbone, character labels or token features. Suppression removes those visual contributions at inference from the already fitted joint reader. In English the optical reader alone got both answers right on 13 mixed articles against 11 for the joint model. A result on this task cannot establish the ability to explain an answer.

In the mixed view, joint versus lexical gained ten English pairs and lost three. The difference was +7.29 percentage points (95% paired article interval 0 to +14.58). It gained zero Chinese pairs and lost two, −2.63 points (−6.58 to 0). Neither lower limit exceeded zero. Of the 67 and nine correct joint extractions, 62 and eight contained unencoded marks. The [full results](result.json) give every treatment, including the 92 English and 249 Chinese earlier families still eligible under the same size and font rules. The [recount](verification.json) verified 23,064 extractions, 235,399 returned cells, 1,026 free answers and 200 intervals. The reader remains experimental.

### Locating a headword

An additional check used authentic subjects from 2,688 previously studied questions. The task is to select the subject in the question itself. On the 1,280 history questions, the lexical reader found 1,242 subjects, getting all four questions right for 294/320 headwords. The other two readers found 1,067 joint and 949 optical. The two earlier writers found 1,094 and 1,082. Correctly identifying an article leaves a separate problem of choosing the requested evidence and the right illustrations.

### What we trained

We retained 9,622 CMRC and 57,820 SQuAD training questions and 118,969 questions requesting a title. We screened overlaps with the reserved questions and text, and kept the earlier title exclusions. Each model saw the [same schedule](training-replay.json) of 552,399 presentations, 278,138,088 visible cells and 17,263 optimizer steps. A six-layer bidirectional model scores intervals of 1–96 cells inside the source. Training maximizes the sum of probabilities on all matching intervals. There were 41,195 presentations with more than one acceptable address. Each fit ran separately on one RTX 4090 D.

| Training job | Learned weights | Frozen language weights | Wall time | Peak device allocation |
| --- | ---: | ---: | ---: | ---: |
| [Joint](fit-joint.json) | 2,933,026 | 79,524,480 | 980.61 s | 1.73 GB |
| [Lexical](fit-lexical.json) | 2,845,858 | 79,524,480 | 970.35 s | 1.67 GB |
| [Optical](fit-optical.json) | 2,562,850 | 0 | 539.08 s | 1.16 GB |

The [joint release](freeze.json) took 219.21 s. The peak allocated 1.96 GB and reserved 19.11 GB differ substantially. These figures cover the interval models and controls on separated inputs. Reading a continuous image has an additional cost.

## Does pooling all addresses for the same answer help?

The primary decoder returns the highest probability location. We also [summed the probabilities](pooling.md) of intervals with identical physical content. For a proposed answer, the frequency of its rarest glyph bounds the number of its occurrences. Multiplying that bound by the best individual probability for the answer gives an upper bound on its total mass. This permits exact elimination before summation. All occurrences contribute to the remaining sums, even those with very small probabilities.

Across 5,766 requests the [exhaustive recount](pooled-replay.json) enumerated 123,201,976 legal locations and 120,714,967 groups. [The reduction](pooled.json) summed 9,751 occurrences of 8,179 candidate groups. It retained all maxima and ties. CPU reductions took 2.62 versus 275.82 seconds. These times exclude score generation and file I/O. Saving the score trace required 594,865,152 bytes. Only 14 decisions changed and **neither primary paired count changed**. We retain location decoding as the default. See the [mathematical check](../theory/interval-mass.json) and [score comparison](comparison.json).

## Trying the reader

Use the [local desk](../reading-layer/use.md) or, on a prepared workstation, run the following from the repository root.

```bash
python -m radial.stream_visual_answer --arm joint \
    --receipt 88711013b0e47ca44edb0e5760bdbe3a7501079bd8b3d7657322277ff57bb911 \
    --question "What is quiet?" --document "The garden is quiet after the rain." \
    --out /tmp/equisymbol-garden
```

The [desk check](../reading-layer/browser/result.json) returns the original ten glyphs of “The garden”. Use `--document-file` and `--question-file` for .eqg files or images. Use `--pool` for the secondary rule. The binary address, answer stream, PNG and details are separate files. In [23 browser and command checks](browser.json) all command outputs agreed with the browser. All 19 cases with frozen counterparts agreed as well. Of the 295 answer rectangles, 139 had no native spelling. This check covers integrity and repeatability, including wrong selections.
