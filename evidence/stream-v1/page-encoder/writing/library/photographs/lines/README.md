# Reading the subject of a printed question

On 2,048 previously used screenshots, a reader that predicts character centres from a whole line opened the correct illustrated dictionary page **1,837 times**, up from **584** with the [earlier cutting method](../). The rest of the stack used the same visual question pointer and the same index. The new reader kept the observed ink at each site beside a proposed printed form. A second visual encoder could inspect uncertain crops. In a difficult browser typeface, the subject was often restored while the pointer chose a different part of the question.

## Opening an illustrated page

The questions ask about a single character. The pointer must choose a complete title picture. A correct page requires the actual indexed record. Each row has 512 questions. Typed counts refer to the same questions printed in the model’s alphabet. Two forms of each question per language give 256 independent family groups for resampling.

| Image | Prior | Typed | Flat | Symbol | Predict | Exchange | Predict gain over prior, 95% interval in points |
|---|---:|---:|---:|---:|---:|---:|---:|
| English sans | 281 | 512 | 460 | 508 | 506 | 508 | 38.1 to 50.0 |
| English serif | 131 | 512 | 469 | 502 | 506 | 504 | 68.0 to 78.5 |
| Chinese sans | 107 | 422 | 378 | 414 | 422 | 420 | 55.5 to 67.4 |
| Chinese serif | 65 | 422 | 401 | 415 | 403 | 415 | 60.2 to 71.7 |

All four Predict groups exceeded the prespecified 75% requirement. The optional visual pass mattered. Predict alone opened 250 pages. Rechecking uncertain glyphs recovered 1,587 more without losing an earlier hit. On 624 screenshots the title was in the reference alphabet but absent from the line fitting material. The direct title never appeared there. With optical rechecking it appeared on 610 and the reader opened the correct page on 535. The reference alphabet gives printed examples of these forms. This is transfer from another representation, with no evidence of invention of a new shape.

## Transfer to a browser

Chromium rendered the first question of each language for 256 development and 256 test families. This used another set of questions from a previous writing study. No dictionary was queried. The metric is a selected title that matches the complete subject bitmap. The [screenshot register](browser.json) and the [question control](canonical.json) identify all inputs. Each test row below contains 256 subjects. The final two columns count visibility anywhere and successful selection after the optional match.

| Test question | Typed | Flat | Symbol | Exchange | Predict direct | Predict visible | Predict selected |
|---|---:|---:|---:|---:|---:|---:|---:|
| English regular | 256 | 238 | 253 | 252 | 66 | 252 | 251 |
| English Ming | 256 | 151 | 81 | 151 | 6 | 245 | 109 |
| Chinese regular | 252 | 223 | 247 | 248 | 71 | 252 | 248 |
| Chinese Ming | 252 | 220 | 236 | 239 | 14 | 244 | 242 |

Only English Ming missed 75%. Within each language we averaged over styles and resampled 256 families 10,000 times. These are paired, unadjusted central intervals in percentage points.

| Test contrast | English | Chinese |
|---|---:|---:|
| Predict minus Symbol | +5.08 [2.93, 7.23] | +1.37 [0.39, 2.54] |
| Predict minus Exchange | −8.40 [−11.52, −5.27] | +0.59 [0, 1.37] |
| Predict minus Flat | −5.66 [−8.98, −2.54] | +9.18 [5.66, 12.89] |
| Symbol minus Flat | −10.74 [−14.26, −7.23] | +7.81 [4.30, 11.52] |

Predict beat Symbol in both languages. It failed the exchanged-target comparison, so we cannot attribute the improvement to predicting the correct embedding. Neither compact head established parity with Flat in English at the two-point margin. Intermediate results and disagreements remain in the [complete comparison](result.json).

### Losing a question around a correctly drawn subject

We checked [agreement across optimal edit alignments](alignment/method.md) between the original question and the proposed pictures. In English Ming, 238 test questions had a unique aligned site. At 133 the subject was drawn correctly but the pointer missed it. In Chinese Ming, 254 had a unique site. The pointer missed only one correctly drawn subject and selected 11 sites with incorrect drawings. Edit locations can differ from physical locations. The [audit](alignment/result.json) retains ties, skipped sites and repeated title images separately.

## Reading complete paragraphs

We printed up to 512 characters from each of 312 documents held out of the line fit, in two typefaces. Each [paragraph](paragraphs.json) was measured as an image. Both views together contain 253,100 reference characters including 422 occurrences outside the standard alphabet. The assigned faces could not render 170 occurrences. Earlier models may know the collections. The edit rate without whitespace divides by 222,208 nonspace characters. Whole matches include spaces.

| Model | Nonspace error, direct | After rechecking | Including spaces after rechecking | Exact paragraphs out of 624 |
|---|---:|---:|---:|---:|
| Flat | 1.820% | 1.769% | 3.055% | 7 |
| Symbol | 3.226% | 0.722% | 1.293% | 48 |
| Predict | 3.607% | 0.725% | 1.128% | 74 |
| Exchange | 3.325% | 0.792% | 1.234% | 51 |

Flat made fewer direct errors. The factored heads left many corrections to the second reader. The rates reversed after that step. Both Symbol and Predict met the additional one-point paragraph limit. Whole paragraph transcription remains unreliable.

## Training four readers

We used 184,800 lines from 6,656 training documents in 13 collections. This gave 3,236,086 labeled sites per pass, including 350,144 spaces. The [press inventory](press.json) records the sources, physical typefaces and coverage. The 14 passes used identical minibatches, corruption masks and initial 237,132-parameter trunk. The [protocol](protocol.md) fixed one seed and the final step, 11,550. Each training run covered 5,052,259 glyph sites with blank patches.

Predict learned to predict a 64-dimensional image embedding from the [relation reader](../../../../../jepa/impressions/relations/) applied to a separate canonical impression. It had one loss on hidden sites and one on visible sites. This joint embedding objective is related to [I-JEPA](https://arxiv.org/abs/2301.08243). A benefit could also come from learning to recognize visible shapes. Exchange preserved the target distribution within each batch but rotated the assignment. Symbol dropped the predictor. Flat used a conventional classifier over all 28,534 addresses.

| Reader | Shipped head | Whole line model | Fit seconds | Board kJ | Peak allocated GiB |
|---|---:|---:|---:|---:|---:|
| [Flat](flat.json) | 2,767,798 | 3,004,930 | 174.48 | 44.973 | 4.260 |
| [Symbol](symbol.json) | 10,088 | 247,220 | 120.98 | 25.218 | 2.866 |
| [Predict](predict.json) | 10,088 | 247,220 | 137.72 | 26.739 | 2.880 |
| [Exchange](exchange.json) | 10,088 | 247,220 | 143.08 | 27.595 | 2.880 |

Board energy covers the GPU counter interval on a single RTX 4090 D. It includes other board activity, excludes host energy and excludes preparation of the training lines. Predict and Exchange trained 15,520 additional predictor parameters and used a frozen 124,480-parameter teacher. The [factorization](alphabet.md) reduces head size 274-fold and total line parameters 12.15-fold. With the same optional optical matcher the line-plus-matcher ratio is 8.42. The separate 329,522-parameter question pointer, print atlas, dictionary and writer have their own costs. This reduction applies to recognizing print.

The [frozen comparison](freeze.json) ran the four readers in sequence on one card. The total was 1,153 seconds and 98.11 kJ for producing both views across 18,880 reader–image pairs, including downstream pointing where applicable. A separate [recount](recount.json) checked 3,001,744 detected sites, 37,760 readings, all title and record decisions and all 212 intervals. The [grade ledger](grades.jsonl.gz) carries hashes and observations. The questions and original materials remain local. None of these scores measures the meaning of a generated response.

## Try a horizontal page

From a source installation with PyTorch, pass a photograph or screenshot to the [visual input layer](../../../../../../../equisymbol/vision.py). Pick a new output directory.

```sh
python -m equisymbol.vision question.png --output question-stream \
    --index models/glyph-stream/lines/press-f32.safetensors \
    --index-sha256 8be5dc237eea94e1f040bf3145e1d69a87fc3899a59433844cd68e88d3a00854
```

Compare the observed and working pictures, including any lost marks. Supply `--pictures-only` to omit the optional text interpretation or `--direct` without index arguments to omit rechecking. The [cached alphabet](index/) adds 7.53 MB and reduced median single-request process time from 10.24 to 2.24 seconds across three fixed cases on this CPU. Without the index, matching builds the same table on demand. For repeated requests keep one loaded object.

```python
from pathlib import Path
from equisymbol.vision import VisualInput
from equisymbol.desk import Desk

layer = VisualInput()
scene = layer.prepare("Read this title. ", Path("title.png").read_bytes())
desk = Desk({"山": "A local entry"}, layer=layer)
hit = scene.ask(desk)
print(hit.status, hit.observed == hit.subject)
hit.save("title-choice")
```

The [aligned scene](../../../../../../../equisymbol/scene.py) accepts typed text, native pieces, photographed or already separated marks, and earlier streams in reading order. A caller can substitute a picture with `scene.replace(i, glyph)` or put the camera observation back with `scene.observe_again(i)`. The resulting scene keeps the original crop for citation. Existing cuts in a saved stream are respected. An unfamiliar form may still be split, missed or confused with a known one. The reference alphabet describes modern print. Vertical layouts, mixed columns and historical photographs require separate evidence.

In [one-core serving](serving.json), 62 selected images took a median 3.12 seconds per warm Predict pass including downstream questions. Compare actual pixels when changing devices. On all 4,720 images, the [host comparison](host/) found 134 differences in working glyph streams. No rechecked title changed correctness, and the selected book records were unchanged. The [next test](context/protocol.md) holds the size of the deployed line reader constant and changes which typefaces and surrounding marks it learns from.
