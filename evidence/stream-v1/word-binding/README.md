# A 14-million-parameter reader that answers with a piece of a photograph

[Run on one CPU or GPU](#try-it) · [Controlled comparison](protocol.md) · [How it works](method.md) · [Mathematics and Lean](relation.md) · [Stronger photographic reader](../glyph-reentry/)

What is the first English word on the white street sign? Here is the original answer returned by the model.

[![Mercer Street. The original reply from the 14M reader](examples/mercer/answer.png)](examples/mercer/answer.eqg)

[Mercer Street, October 2012](../printed-address/sources/mercer.jpg), cropped from Garblesohong's [photograph](https://commons.wikimedia.org/wiki/File%3AHK_Central_219_Queen%27s_Road_Mercer_Street_name_sign_Oct-2012.jpg), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The image links to its anonymous, editable glyph packet. The secondary spelling is **mercer**. Feeding those marks back into the model and asking what they say also produced **mercer**.

A second case exposes a limit. The question about [Li Yuen Street](../printed-address/examples/en-C/question.png) needs exit **C**. The small reader [returned K](examples/en-C/answer.png). Across the directory it spelled just 1/11 letters correctly in English and 0/11 in Chinese. The [8B writer](../glyph-reentry/) returned 11/11 and 10/11 respectively. The directory and cutouts are from FAIWOODAS Shaumi's [Central station photograph and adaptations](../printed-address/examples.md), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). These are public interface checks. For further source credits, including Whitty Street, see the [photograph register](../printed-address/examples.md).

## How much information comes from the question?

A convolutional eye proposes word regions at three sizes. It encodes each one and the words cut automatically from an image of the question. A learned model lets each possible answer recruit other parts of the photograph as evidence. Each of four roles can use one context region or none. The reader sums the weights of the resulting assignments and returns the original pixels of the winning region. A separate spelling head can suggest letters. Its probability features enter the decision network, but no OCR strings, answer list or pretrained language model are used.

We tested all 1,584 previously selected questions on 1,349 photographs from [TextVQA and TextOCR](../printed-address/edition.json). At least six of ten people agreed on a word with a unique matching annotation in that picture. The location criterion requires at least half overlap by intersection over union. The third column requires a matching spelling and a natural stop. The last column requires both. Earlier development results on this panel are known. The comparison tests a restricted reading task.

| Condition | Location | Spelling | Both |
|---|---:|---:|---:|
| Detector peak | 390 | 293 | 287 |
| Largest among ten peaks | 445 | 277 | 274 |
| Trained without questions | 684 | 498 | 489 |
| Binding with question erased | 552 | 373 | 368 |
| Binding with another question | 428 | 309 | 304 |
| Binding without character features | 750 | 530 | 520 |
| **Binding** | **881** | **629** | **617** |
| Mean interaction | 897 | 638 | 626 |
| Selection alone | 908 | 643 | 632 |
| Shuffled prediction targets | 893 | 624 | 616 |
| Earlier 8B patch classifier | 581 | 1,296 | 523 |
| Earlier 8B median edges | 935 | 1,296 | 840 |
| Later 8B map and returned glyphs | 1,316 | 1,296 | 1,190 |

The last row is a descriptive comparison on the same cases, from the [separate search experiment](../glyph-reentry/result.json). The small reader beat its own erased-question control by 20.8 percentage points (paired 95% interval 18.1 to 23.4), exchanged questions by 28.6 (26.0 to 31.2) and the trained blind reader by 12.4 (10.1 to 14.8). For 159 pairs of disjoint targets on a single photograph, both answers were correctly located on 25 pairs and both were reversed on two. The visual question makes a measurable difference. Training accuracy alone gave a misleading impression. The final training pass chose 95.2% of assigned training indices while only 55.6% of the development crops met the overlap criterion. The two measures use different targets.

There was **no reliable advantage** for summing over alternatives versus their mean (−1.0 points, −2.9 to 0.9). The extra prediction of the hidden answer's visual representation also failed to help against selection alone (−1.7, −3.7 to 0.3) and shuffled targets (−0.8, −2.7 to 1.2). We keep the originally designated Binding reader available for its measured use of the question. Model choice was fixed before these results. All intervals resample whole photographs 10,000 times.


## What the parameter reduction buys

The [two visual networks](../glyph-reentry/) contain 7,829,093 and 5,271,429 parameters. Selection adds 1,005,669. The **14,106,191** deployed parameters are about 1/623 of the 8,783,399,883 in the previous 8B reader and median-edge head. Prediction adds 375,648 during training only. Fewer parameters came with lower accuracy. The difference from the median-edge reader was −3.41 points for location (−6.51 to −0.32) and −14.08 for both tasks (−17.28 to −10.96). This misses the three-point location allowance. The penalty is larger against the new 8B reader using the same eye. A parameter ratio cannot establish a corresponding speed or quality gain.

* We used all 11,129 eligible training questions on 9,488 photographs. The photograph identifiers and decoded images were disjoint from development. The [input inventory](source.json) records 327 repeated questions. Estimated word counts agreed with whitespace splitting on 1,070 of 1,584 development questions. There were fewer regions on 512 and more on two. No question was dropped.
* Proposals reached the overlap threshold on 1,472 development requests. Binding found 576/1,159 in the narrower set, 311/608 for words shorter than one original grid row and 141/247 for spellings absent from the visual training labels. These groups overlap. The model returns a candidate even if it cannot see the target.
* The [five fits](fit.json) ran for 16 passes each, 2,784 updates of up to 64 requests per condition. [Visual preparation](observe.json) took 440 s of device time and all five fits together took a further 103 s on an RTX 4090 D. These steps used 86.6 and 17.3 kJ of whole-board energy respectively. They reused the previously trained [eye](../glyph-reentry/).
* The [independent numerical check](seal.json) replayed 38,016 decisions and 456,192 changes to the available context. Recomputing the assignment sums in double precision changed no selected site. Of 152,064 context removals with the original question, 407 changed the selected answer across 185 questions. The mathematical bound certified 151,050 unchanged choices. Certification concerns the trained decision, irrespective of its correctness.
* A [fresh process](product.json) needed 2.28 s to answer the first question. On all 159 paired photographs in both orders, the median was 36.46 ms for a new picture and question and 6.70 ms for a second question on an open photograph. This includes returning the word as a glyph. It excludes loading the model, file I/O and logging. The 636 calls on warm weights agreed with the frozen pixels, positions, spelling and stops. Earlier 8B timings use different computation boundaries.

## Try it

Use Python 3.10, [the standard fonts](../local-illustrations/usage.md) and an empty output directory name. The reader needs no 8B download. The CPU is the default. Add `--device cuda` for GPU execution.

```sh
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git visual-word
cd visual-word
git show HEAD:bind-word-files.txt | git sparse-checkout set --no-cone --stdin
git checkout
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reader.txt
python -m equisymbol.bind_word --page evidence/stream-v1/printed-address/sources/mercer.jpg \
  --text 'What is the first English word on the white street sign?' --out street
python -m equisymbol.bind_word --page street/answer.png --text 'What word do you see?' --out again
```

Open `answer.png` or load `answer.eqg` as a single mark. The JSON contains the proposed spelling, coordinates, question segmentation, candidate scores and the context distribution of each role. A question can also enter as an image (`--image`), a saved stream (`--glyphs`) or a JSON array of native content token IDs (`--tokens`). The first example returned identical marks through all four interfaces. The code accepts arbitrary marks. The training questions were printed in English.

[Runtime](../../../equisymbol/bind_word.py) · [Training](../../../research/word_binding/fit.py) · [Emissions](emit.json) · [Full measurements](result.json) · [Recount and 44 intervals](recount.json) · [Weights](../../../models/glyph-stream/word-binding/)
