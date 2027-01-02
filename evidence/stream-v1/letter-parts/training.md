# Learning the parts of a printed letter

[Comparison](protocol.md) · [Sources and exclusions](population.json) · [Camera](../../../equisymbol/letter_parts/eye.py) · [Rendering](../../../research/letter_parts/draw.py)

## Training images

The German GSD and Spanish GSD collections have 13,813 and 14,187 training sentences. Vietnamese VTB has 1,400. The parser accepts the Vietnamese convention of an equals sign immediately before the sentence. After normalization we exclude four German sentences and seven Spanish sentences with matching fields or sequences in the selected evaluation. We split the remaining material at every withheld or unrepresentable letter. Each draw uses 24 consecutive marks without a leading or trailing space.

A batch has 20 German, 20 Spanish and eight Vietnamese windows drawn without replacement until the corresponding pool runs out. A new permutation then starts. Sixteen more strips interleave the available forms in random order to keep rare letters in view. Those strips have spaces at a subset of interior positions. The two sources of practice give 786,432 windows of continuous text and 262,144 strips of individual letters per camera.

One font, baseline and advance rule holds through a line. We use eight regular or bold faces from Noto, FreeFont and DejaVu. A 44-pixel render supplies subpixel samples for each final 32-pixel strip. The baseline, bearing, stroke profile, tracking, slant, contrast, spread and noise vary with the line. We preserve proportional advances and allow ink to cross into adjacent cells. The CNN sees the entire line, without coordinates or character boxes.

## One alphabet

The readout covers 426 symbols, one other cell and the CTC blank. The first condition gives each of the 428 outcomes its own affine score. The second uses 172 bases and 32 groups of combining signs, including the empty group. It adds the two affine scores of a legal letter. There is one more score for blank. A single softmax normalizes each frame. This shares evidence within a letter family while restricting the relative scores the reader can learn. The blank has initial logit $\log(2\times427)$ in both cameras. All letter scores start at zero.

Both use the same newly initialized visual stem and four contextual blocks. The input is a 32 by 576 strip. One frame corresponds to a stride of four pixels. We minimize the unabridged CTC negative log likelihood divided by 24, using AdamW with betas 0.9 and 0.99, weight decay 0.01, a gradient norm limit of 1 and a cosine schedule from 0.001 to 0.00003 after a linear rise over 512 steps. We use 16,384 updates and no intermediate choice of weights. All 1,048,576 line images per camera enter an ordered digest. The complete target and image digests and starting stem must agree. The terminal byte stream must reopen on CPU and reproduce the first training decisions before any evaluation.

## Evaluation material

The [MLQA development set](https://github.com/facebookresearch/MLQA) yielded 230, 236 and 186 eligible titles in German, Spanish and Vietnamese. We used 128 in each language. The 384 examples include 17 shared question identifiers between German and Spanish, 17 between German and Vietnamese and 23 between Spanish and Vietnamese. Comparisons remain separate by language. Published question IDs are used only to bind records. Eleven, twelve and twelve questions respectively failed the test-font coverage screen. Some symbols can be printed but have no explicit class. There are 83, 130 and 64 such occurrences among the selected inputs. No selected example matched either monitored reading course under the stated text screen.

The six withheld forms occur on 90 German pages with questions, 113 Spanish and all 128 Vietnamese. The smallest number of combining-sign examples before sampling was 120 for the horn with dot below. No model has read these evaluation pictures at the time of this specification.

## Sources

Credit goes to the contributors of [German GSD](https://github.com/UniversalDependencies/UD_German-GSD/tree/r2.16), [Spanish GSD](https://github.com/UniversalDependencies/UD_Spanish-GSD/tree/r2.16) and [Vietnamese VTB](https://github.com/UniversalDependencies/UD_Vietnamese-VTB/tree/r2.16). We use their [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) training material as described above. The [source script](../../../research/letter_parts/fetch.py) verifies each original training file, README and license. We keep text and images on the training workstation. For multilingual questions see [Lewis et al., MLQA](https://aclanthology.org/2020.acl-main.653/).
