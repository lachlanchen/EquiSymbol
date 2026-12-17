# Finding a passage beyond the first window

[Article selection](articles.md) · [Protocol](protocol.md) · [Position probabilities and proofs](theory.md) · [Fit](fit.json) · [Predictions](freeze.json) · [Independent replay](replay.json) · [Results](result.json)

Reading a whole article recovered 128 exact locations in 448 questions on the original glyphs. Reading the opening window alone recovered 98. The whole reader answered 27 of the 126 questions with all accepted evidence after the opening window. Erasing the question left 28 correct locations in 448. Even with the question, 320 selections missed the reference. A displayed passage is a quotation that the reader selected. It may be irrelevant or incomplete.

## Learning how to compare distant marks

On the training side of [NewsQA](https://arxiv.org/abs/1611.09830), restore the whole article around each of 60,564 questions from the earlier reading course. Each window includes the complete question and enough room to see an answer of up to 96 marks. Consecutive windows share 192 marks. The reader measures the same physical interval in one or two contexts. Each view of a repeated interval receives half of its local weight. The reader estimates a probability for each window, then adds the contributions of all views of a given interval before selecting its position. Only the chosen interval can supply the answer pixels.

With 2,310 additional coefficients trained on 255,704 windows, the reader can weigh a confident selection in one part of the article against a weaker one elsewhere. The coefficients act on features of the question, possible answers and uncertainty of the frozen six-layer reader. The geometry-only control (Zero) allocates probability according to counts of available regions after splitting the duplicates. For a constant field every unique interval is then equiprobable. The learned distribution also stays unchanged if a constant is added to every score in just one window. This invariance lets the reader compare windows whose local training supplied no common origin for the scores.

## Main comparison

Two questions per article on 224 unfamiliar English articles from the development set of [MRQA](https://github.com/mrqa/MRQA-Shared-Task-2019). Each method saw all 448 requests per format. The two pictures show the same sources, so the three rows measure repeated reading. The overlap screen excluded known 47-character matches in 9,258,002 earlier records. Other exposure in the original multilingual pretraining is unknown.

| Input | First | Raw | Local | Overlap | Zero | Learned | Learned, question erased | Learned, both correct out of 224 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Glyph stream | 98 | 125 | 107 | 129 | 103 | 128 | 28 | 18 |
| Sans serif | 85 | 107 | 96 | 110 | 91 | 109 | 27 | 15 |
| Serif | 94 | 115 | 92 | 116 | 88 | 122 | 24 | 18 |

First uses only the opening window. Raw compares the original scores directly and Local separately normalizes each window. [Overlap](../overlap-reading/) uses common intervals to establish the relative weight of neighboring windows. All six methods receive identical local scores within each condition. Location credit uses the source coordinates. Exact spelling after decoding the learned selection was correct on **128, 102 and 120** questions. Of 123 late questions on each print, 22 and 27 were located correctly. Detection can change which intervals are late. The [score ledger summary](result.json) includes stringent pixel coverage and the accepted spelling comparison separately.

| Input | Subtract from Learned | Gains | Losses | Difference, points | 95% interval, points |
|---|---|---:|---:|---:|---:|
| Glyph stream | first | 33 | 3 | 6.70 | +4.24 to +9.38 |
| Glyph stream | raw | 8 | 5 | 0.67 | −0.89 to +2.23 |
| Glyph stream | local | 29 | 8 | 4.69 | +2.23 to +7.14 |
| Glyph stream | overlap | 7 | 8 | −0.22 | −2.01 to +1.56 |
| Glyph stream | zero | 33 | 8 | 5.58 | +2.90 to +8.26 |
| Glyph stream | erased | 108 | 8 | 22.32 | +18.08 to +26.79 |
| Sans serif | first | 26 | 2 | 5.36 | +3.13 to +7.81 |
| Sans serif | raw | 8 | 6 | 0.45 | −1.12 to +2.01 |
| Sans serif | local | 20 | 7 | 2.90 | +0.67 to +5.36 |
| Sans serif | overlap | 6 | 7 | −0.22 | −1.79 to +1.34 |
| Sans serif | zero | 26 | 8 | 4.02 | +1.56 to +6.48 |
| Sans serif | erased | 90 | 8 | 18.30 | +14.29 to +22.32 |
| Serif | first | 32 | 4 | 6.25 | +3.79 to +8.93 |
| Serif | raw | 11 | 4 | 1.56 | 0.00 to +3.13 |
| Serif | local | 35 | 5 | 6.70 | +4.24 to +9.15 |
| Serif | overlap | 12 | 6 | 1.34 | −0.45 to +3.35 |
| Serif | zero | 39 | 5 | 7.59 | +4.91 to +10.27 |
| Serif | erased | 106 | 8 | 21.88 | +17.63 to +26.12 |

Each of 10,000 percentile draws within a format resamples whole articles, preserving the two questions and all methods. On the prior 128 long paragraphs (256 questions) Learned located 177, 156 and 167 answers, and Overlap located 174, 159 and 165. The new model meets the criteria for use across long articles. The intervals against Overlap include zero in all three formats. The new comparison establishes an advantage over the restricted opening view. It leaves an advantage over the strongest full-page comparator unresolved.

## Implementation and cost

[Feature collection](features.json) took 173.25 s on one RTX 4090 D. The convex fit used one CPU core for 147.00 s, reaching a maximum absolute gradient of 9.23e-8 after 178 iterations. The 18,480-byte [scale vector](scale.f64) brings the 20,519,132-entry reader to 20,521,442 entries. The optional title selector and the external document library add to that total. The full comparison across 1,056 presentations, all methods and the question erasures took 334.91 s, including reading, scoring, assembly and archival. Individual query times require a separate measurement. All 25,344 decisions and both corresponding streams were reconstructed from the saved outputs. Maximum probability error was 2.78e-15. Cases and original answer pixels remain local.

```sh
python -m equisymbol.read_articles \
  --manifest .local/stream-v1/visual-phrases/bound/model.json \
  --sha256 93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc
```

Run at the repository root with the original Bound assets. Open the address printed by the command. The Book desk takes text, an image, an editable glyph stream or token IDs. Choose **Find a passage**. The short path still applies up to 960 marks including the question. Longer sources take questions of up to 256 marks. The tested articles had 961–4,096 characters apiece. The interface allows up to 8,192 marks, and selections in that additional range have no accuracy measurement here. The page remains editable and the returned evidence is drawn from the unedited source.

## Using the returned marks

The browser now uses the same 2,310 coefficients for long inputs. The ordinary example remained on its original path. For the [browser check](browser.json), we selected the first correct region fully beyond the first window in article order for each view. The same question met that rule in all three views of one article. This is an illustration selected for success. Its 42-mark question left 918 marks available in the opening window. The browser searched four windows. Both the original and proposed images matched the GPU answers, byte for byte, in all three views.

A position in a glyph stream belongs to that particular reading of the page. The initial check of identical offsets across devices failed. On the sans image the CPU detected 2,858 marks and the GPU 2,856. Six rectangles occurred only on CPU and four only on GPU. The selected interval began one mark later on CPU. On the serif image both detected 2,865 marks, though five rectangles were specific to each device. A [second check](physical-browser.json) repeated the same browser actions. It verified that each complete ordered sequence of selected rectangles occurred exactly once in the CPU reading and matched the GPU selection. The direct glyph address also matched. To cite a region across devices use the original page with its image coordinates. An ordinal alone can refer to a different mark.
