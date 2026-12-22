# Which object carries the word?

[Reader](../../../equisymbol/read_surround.py) · [Fit specification](method.md) · [Comparison fixed before fitting](protocol.md) · [Derivation and Lean proof](theory.md) · [Numerical results](result.json)

What is the first English word on the white street sign? The reader returns the lettering as it appeared in the photograph. Click the answer for the corresponding glyph stream.

[![Crop of the Mercer Street sign](examples/mercer/answer.png)](examples/mercer/answer.eqg)

[Garblesohong, Mercer Street, October 2012](https://commons.wikimedia.org/wiki/File%3AHK_Central_219_Queen%27s_Road_Mercer_Street_name_sign_Oct-2012.jpg), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), cropped by the model. On this request, text, image, native indices and anonymous glyphs gave the same region, packet, spelling and stop. Presenting the answer glyph as a new image and asking what it said also returned **mercer**.

| Exit asked for | Statue Square (K) | Li Yuen Street (C) |
| --- | --- | --- |
| Mark selected in the photograph | [![Correct K](examples/en-K/answer.png)](examples/en-K/answer.eqg) | [![The same K instead of C](examples/en-C/answer.png)](examples/en-C/answer.eqg) |

Both errors of selection and errors of reading affect the answer. In this example the selected **K** is legible in both outputs. The model was wrong about the location in the second case. In the [full set of 24 demonstrations](examples/), the reader produced one of eleven correct letters on English questions about the directory and none on Chinese questions. It also selected [Station](examples/whitty/answer.png) when asked for an exit code on the second street sign. These illustrations were fixed in an [earlier experiment](../printed-address/examples.md). Station crops by the model from [FAIWOODAS Shaumi, Central MTR, August 2022](../printed-address/sources/station.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [Sources, authors and licences](../printed-address/examples.md#sources-and-rights).

## Information carried by the surroundings

Two resolutions serve different purposes. The [eye for print](../glyph-reentry/) finds and reads candidate words in both the scene and the pictured question. A frozen [DINOv2-S/14](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) views the whole photograph once. A trained [selector](../../../equisymbol/visual_dialogue/surround_reading.py) sees the neighbourhood of each word and predicts which region to hand back. It uses neither a transcription nor a large language model. The spelling is a separate readout after selection.

On [TextVQA](https://arxiv.org/abs/1904.08920) we fitted six selectors with the same architecture and varied only the additional scene information. Three seeds, 16 passes per fit, 11,129 training questions on 9,488 photographs. The table gives the first seed, fixed in advance for deployment. The last two rows of the main comparison use the same inside and outside patches. Difference compares two area-weighted means. Separation fits a background and a contrast, taking account of what fraction of each patch falls inside a word. Under a bounded mixture model this gives a [minimax estimate of contrast](theory.md). The experiment tests whether that property helps answer questions.

| Information used | Correct region | Exact spelling | Both |
| --- | ---: | ---: | ---: |
| [Best prior small reader](../word-binding/) | 908 | 643 | 632 |
| Print, without new photograph features | 906 | 652 | 641 |
| Global photograph average | 876 | 627 | 612 |
| Word interior | 919 | 655 | 644 |
| Neighbourhood mean | 909 | 644 | 631 |
| Difference | 956 | 673 | 662 |
| **Separation** | **955** | **684** | **670** |
| Separation with the patch grid turned upside down | 735 | 531 | 520 |
| Separation with the question removed | 598 | 439 | 433 |
| Separation with another question | 475 | 324 | 319 |

All 1,584 validation questions on 1,349 photographs were used in earlier comparisons. Each requires a single word with a unique annotated location. A correct region has intersection over union of at least one half. All proposals, failures and stops count. The 159 pairs of different questions about the same photograph yielded 38 pairs with both locations correct and two with both locations reversed. Among 247 questions with spellings absent from the visual training labels, 147 had a correct region and 77 also had an exact spelling. Exposure during pretraining is unknown.

Averaging the three fits, Separation gained **4.44 percentage points** over print alone for location (95% interval 2.97 to 5.87) and **2.86** for both (1.69 to 4.03). The corresponding gains over the global photograph were 4.36 and 3.01. Rotating only the scene features cost 13.57 and 8.84 points. Intervals use 10,000 paired resamples of photographs conditional on the fits.

**The useful information is local.** The correction for mixing did not improve over simple Difference. It cost 1.12 points on location (−2.23 to −0.02), with an inconclusive difference on both (−0.27, −1.13 to 0.59). Decision quality and optimal estimation of a contrast are different objectives. The [independent recount](recount.json) checked 42,768 decisions, 144 intervals and the paired questions.

The first fit improved on the earlier small reader by 113 wins and 75 losses on both criteria together, a net gain of 38 (2.40 points, 0.69 to 4.10). This qualifies the model as an optional small reader. A [larger reader with a second spelling check](../visual-competition/) reached 1,190 on the same joint measure.

## Resources

The selector has 1,231,109 parameters. Adding 7,829,093 for detection, 5,271,429 for matching and 22,056,576 for DINOv2 gives **36,388,207**. The 8,783,399,883-parameter comparator is 241 times as large. That ratio measures model parameters only. The small reader cannot produce general language and still has to find every candidate.

The [extra scene observations](observe.json) and [18 fits](fit.json) took 161.3 and 341.5 seconds including startup, and 20.9 and 62.5 kJ respectively on one RTX 4090 D. These are whole-board energy readings. This reused the [prior optical observations](../word-binding/observe.json), the pretrained encoder and the weights of the eye. [Validation generation](emit.json) took another 167.6 seconds. All response addresses were [checked before grading](seal.json).

[Serving checks](product.json) reproduced the outputs of all 636 requests across the 159 pairs, in both orders. After loading, the median time to answer on a new photo was **46.9 ms**, including 39.8 ms median to open the scene. Reusing it for the next question took **6.3 ms**. The corresponding [earlier reader](../word-binding/product.json) medians were 36.5 and 6.7 ms. Opening a fresh process and writing the first public example took 4.90 s. Different runs can have different startup costs.

## Try it

With Python 3.10 and the [standard fonts](../local-illustrations/usage.md), obtain the small reader and the pinned image transformer. The CLI runs on CPU by default. Use `--device cuda` for a GPU.

```sh
git clone --filter=blob:none --no-checkout https://github.com/lachlanchen/EquiSymbol.git surrounding-word
cd surrounding-word
git show HEAD:surround-files.txt | git sparse-checkout set --no-cone --stdin
git checkout
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reader.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/dinov2-small', revision='ed25f3a31f01632728cabb09d1542f84ab7b0056', allow_patterns=['config.json','model.safetensors'],local_dir='dino')"
python -m equisymbol.read_surround --backbone dino --page evidence/stream-v1/printed-address/sources/mercer.jpg \
  --text 'What is the first English word on the white street sign?' --out sign
python -m equisymbol.read_surround --backbone dino --page-glyph sign/answer.eqg \
  --text 'What word do you see?' --out read-again
```

Read the [command](../../../equisymbol/read_surround.py) or use `Reader.open` to keep a photo in memory. A question can also enter as `--image`, `--glyphs` or `--tokens` (a JSON array of the reader's native indices). The supplied model learned from printed English questions. Inspect `answer.png`, reuse the original marks in `answer.eqg`, or check `reply.json` for the selected box and the effect of changing the image field or erasing the question. The model can return a legible wrong word. Use the original document to check the answer.
