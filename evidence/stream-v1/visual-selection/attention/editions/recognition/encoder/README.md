# Reading historical drawings and returning them unchanged

The previous reader recognized 1,088 of 13,701 historical drawings one at a time. After training the visual encoder on other hands, the new reader recognized **10,183**. The change was much smaller when people would need the answer to a question. The same native language model with the new sensor found 28 of 152 Chinese answers on edited pages, up from 26 with [the earlier contextual model](../). On English handwriting the count fell from 98 to 73 of 192.

## What came from the strokes?

Each mark has two views. A 48-pixel square follows the strokes closely. A second, 16-pixel square preserves the position in the line. A convolutional network predicts a distribution over 34,840 names and a second distribution over print, handwriting and historical forms. It receives no source name, script category or list of possible answers. The [two networks](design.md) saw the same images in the same order, down to the sampled deformations.

| Original images | Number | Previous contextual model used alone | Full table | Shared directions |
|---|---:|---:|---:|---:|
| EMNIST ByClass | 116,323 | 68,283 | 101,840 | 101,063 |
| Hanziyuan | 2,514 | 235 | 1,768 | 1,500 |
| EvoBC | 9,220 | 654 | 6,700 | 5,951 |
| OBIMD | 1,967 | 199 | 1,715 | 1,671 |
| Historical total | 13,701 | 1,088 | **10,183** | 9,122 |

A recognized mark matches the recorded character. Some historical signs admit multiple readings. This test measures agreement with one recorded name. Of the 13,701 historical inputs, 524 lack that name in the output alphabet. All count as misses. Giving each observed historical label equal weight lowers the full model's accuracy from 74.3% to 53.3%. See the [original image sources](../../../../../heritage/inventory.json), [exclusions](../sources.json), [individual observations](isolated-freeze.json) and [counts](result.json).

## What did sharing save?

| One RTX 4090 D | [Full table](dense-fit.json) | [Shared directions](field-fit.json) |
|---|---:|---:|
| Learned output rows | 34,840 | 772 |
| Weights in those rows | 5,574,400 | 123,520 |
| Parameters in the entire new sensor | 6,739,459 | 1,288,579 |
| Saved model, bytes | 26,979,148 | 5,175,620 |
| Elapsed seconds | 534.5 | 538.2 |
| Peak allocated GPU bytes | 3,612,578,816 | 3,570,397,184 |

The shared model adds four indexed vectors and normalizes the result before scoring each candidate. Both models trained for 65,536 updates of 512 marks, or 33,554,432 presentations including repeats. They used one GPU at a time. The 5.23-fold parameter reduction applies to the new sensor. The shared model lost 0.67 percentage points on EMNIST and 7.74 points on the pooled historical test. The latter exceeded the two-point limit in the [comparison](design.md). The result favors retaining the full table when using this sensor. The two runs give no evidence of a training speed advantage.

## What did a reader understand?

For questions we started with the print reader's context estimate. A new sensor could change a reading only if it gave a combined score of at least 0.95 to handwriting and history and at least 0.50 to a character. Either way, the output remains the input pixels at the predicted positions.

| Edited pages | Further print training | Earlier hands model | Full table | Shared directions |
|---|---:|---:|---:|---:|
| English changed letters read correctly, 19,213 | 2,090 | 18,593 | 12,794 | 12,379 |
| Chinese changed characters read correctly, 4,531 | 231 | 1,935 | 2,944 | 2,376 |
| English exact answers, native model, 192 | 27 | **98** | 73 | 73 |
| Chinese exact answers, native model, 152 | 22 | 26 | **28** | 27 |
| English exact answers, Qwen attention, 192 | 77 | 120 | 102 | 101 |
| Chinese exact answers, Qwen attention, 152 | 34 | 34 | 31 | 34 |

The questions use [MLQA passages with substituted forms](../../). They are a controlled test of reading different hands. A correct answer needs an exact interval of the original pictures. In 23 of the 73 English and seven of the 28 Chinese successes, the full-table reader still had a reading error inside the reply. Independent symbol recognition and faithful visual output measure different abilities.

The full sensor's English answer rate improved over continued print training by 24.0 percentage points (95% article interval 17.2 to 30.7) and declined against the previous adaptation by 13.0 points (−19.8 to −6.3). For Chinese the corresponding changes were +3.9 (−1.3 to 9.2) and +1.3 (−3.9 to 6.6). The cross-language answer improvement criterion failed. We keep the earlier reader available. These comparisons reuse the [same questions](../../sources.json). Histories of individual forms can overlap language pretraining.

The [verification](verification.json) checked 6,192 answer packets across all readers, changes and controls, along with 979,068 input positions counting the two new sensors separately. [All question grades](questions.jsonl.gz) use the [frozen responses](freeze.json).

## What can an unfamiliar character look like at output?

In a [browser check](browser.json) on the [running desk](http://127.0.0.1:8180/read?pointer=native&strokes=1), four pages entered twice, once as an editable binary stream and once as a standalone image sheet. Both formats gave the same decisions on each page. The sensor changed 8, 41, 58 and 8 readings respectively. We replaced a selected picture with a new drawing in each reply and asked the same question again. Both English drawings and one of the two Chinese drawings returned unchanged. In the fourth case the model chose a different interval. The [example selection](interface.md) used earlier answers, so these four trials check the interface. Copying a drawing does not establish its meaning.

The [local CPU command](../../../../../../../radial/read_strokes.py) reads marks separately. It accepts a single drawing, a page to segment, a typed string to render or a previously downloaded stream. The fitted states and the original private materials remain local. Use a new directory for each run.

~~~sh
python -m radial.read_strokes --mark drawing.png --output drawing
python -m radial.read_strokes --scan page.png --encoder field --output marks
python -m radial.read_strokes --stream marks/glyphs.eqg --output revisit
~~~

Open `glyphs.html` offline to read the unidentified shapes. Each entry in `votes.json` gives the source address, an exact canonical name if available, and up to five hypotheses. A blank or a first probability below 0.5 leaves the reading unset. The encoder sees one picture at a time, so it can confuse letters with digits or overlook a familiar printed character. For reading a page with context, use the [page reader](../../../../../../../models/glyph-stream/reading/cuts/). The [twelve command checks](commands.json) reproduced the first isolated prediction from each collection for both classifiers, then carried 151 automatically segmented positions from a page through both file formats. Re-entry gave identical pixels and hypotheses.

## What does the smaller classification layer cost?

The compact projection first computes 772 inner products and then adds four values per character, using a saved reciprocal norm. The normalized table takes 22,297,600 bytes as 32-bit floats. The factored representation needs 912,160 bytes including indices and scales. On [one CPU core](projection.json) the time in milliseconds for the whole batch was as follows. Each cell is the median of 11 measurements. The visual network is timed separately.

| Marks | Visual network | Prepared table | Compact | Compact with numerical check |
|---|---:|---:|---:|---:|
| 1 | 1.948 | 1.249 | 0.216 | 0.327 |
| 8 | 8.094 | 2.738 | 0.711 | 1.169 |
| 128 | 145.827 | 18.768 | 19.805 | 30.147 |

The [checked implementation](../../../../../../../radial/stream_script_projection.py) recomputed 518 borderline cases in blocks. All 130,024 winning addresses and substitution decisions matched the prepared classifier. The two stored probabilities differed after rounding to half precision on 884 inputs. Equality of the two decisions here is an empirical result. For 128 marks the prepared matrix was faster.

A [contextual combination](fusion/) lets the model consult these stroke measurements while reading each mark in a passage. It read 3,428 of 4,531 Chinese substitutions correctly. The native assistant answered 27 of 152 questions, one more than with contextual reading alone.
