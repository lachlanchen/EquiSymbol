# Quoting a page before assigning each mark a name

On the same English article a reader may need to return one passage for a question about a place and another for a question about a date. We use the language model's attention immediately before its first answer token to help locate the two ends of a quote. **The returned answer consists of the source glyphs at those positions.** No transcription has to reproduce the page's handwriting.

The [training set](material.json) comprises 57,820 English SQuAD and 9,622 Chinese CMRC requests. A trained visual reader estimates spellings, and we align each attention head back to the original glyphs through byte positions. A small network scores all legal start and length pairs jointly, up to 96 glyphs per reply. A prediction can fail by selecting the wrong place even when all its pixels are exact copies. See the [design](design.md), [estimator](estimator.md) and [learned parameters and training traces for the native model](fit-native.json).

## Reading two questions about the same passage

| Selector | English, 192 questions | Both, 96 articles | Chinese, 152 questions | Both, 76 articles |
|---|---:|---:|---:|---:|
| Previous visual selector | 67 | 11 | 9 | 0 |
| Visual control | 65 | 12 | 14 | 1 |
| Native attention | 100 | 24 | 30 | 4 |
| Qwen attention | 120 | 38 | 31 | 3 |

An answer had to match an accepted interval of original pictures on a page of mixed type. Of the 100 English and 30 Chinese native successes, 96 and 26 contained marks without a canonical pixel address. The primary question concerned the two-answer column. The native model gained 12.5 percentage points over the new visual control in English (95% article interval 4.2 to 20.8) and 3.9 in Chinese (0 to 9.2). Neither attention selector passed the prespecified superiority test across both languages. Both met the separate thresholds for trying an optional interface. Prior model exposure to original texts cannot be ruled out.

[Zeroing the attention channel](stability.json) in the trained native selector changed 3,023 of 3,078 intervals across all panels and printings. This operation takes an input away from a network trained to use it. The separately fitted visual control gives the relevant comparison for learning. All 15,390 responses and their score arrays were [checked after release](verification.json). The [Lean development](../../../../research/formal/StreamOriginalSpan.lean) and [axiom audit](../../theory/original-span.json) cover interval recovery, image identity and margins. They do not predict which answer a person would accept.

## Reading a new page

The local installation needs the matching model files in the [fit manifest](fit-native.json). Use an unused output directory.

```sh
python -m radial.quote_page --model native \
  --fit 5537d5d37ba1ab05daf3426b361ab90fef815591d84a8c2dcc3358f2cfb9daa9 \
  --scan page.png --question "Where did they meet?" --output reply --compare
```

A saved stream or ink-only HTML page works with `--stream`. For a photographed or hand-edited question use `--question-scan` or `--question-stream`. The [local reading room](http://127.0.0.1:8180/read?pointer=native) also accepts pictures on both sides. Keep the answer file together with its source. An interval address by itself contains no picture.

[In Chromium](native-browser.json) all 24 exports on the eight [selected requests](interface.md) matched the pixels at their actual locations and could be read again. A new, unnamed drawing inside the predicted region returned in three of four interventions for each of the visual and native readers. Two interventions moved the answer away from the drawing. The examples include successes and failures selected using previous scores, so these counts describe a file and routing check.

Seven of eight CPU intervals matched their original batched GPU predictions. In request 458 the native model began at offset 220 instead of 212. Both readings were identical. The winning margin on CPU was 0.000725. Substituting the archived attention array back into the same CPU selector recovered offset 212 with margin 0.0271. The [replay](native-replay.json) identifies sensitivity to the attention measurements. It does not isolate the effects of precision, device and batch composition.

A [matched comparison of decoder states](states/) tests whether the words a model is ready to generate help it find the right images.

Explore [handwriting and historical substitutions](editions/) and [reading continuous pages](../camera/focus/). The full [results](result.json) include alternate printings and controls.
