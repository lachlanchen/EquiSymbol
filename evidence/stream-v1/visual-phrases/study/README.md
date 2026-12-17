# A page you can take apart and read again

[Start](start.png) · [Chinese](chinese.png) · [Narrow screen](mobile.png) · [Browser record](browser.json) · [Server](../../../../equisymbol/study.py) · [Test](../../../../research/visual_study/browser.py)

The Book desk keeps two versions of a source. One preserves the original marks. The other holds the marks read by the model. The highlight traces a selected answer back to the page. **Open as page** feeds the visible answer into the reader again. **Save .eqg** exports a sequence of marks that can include pictures without text codes.

[![The reader selects The baker from a picture of a sentence, with the corresponding region highlighted on the left](read.png)](read.png)

## Try a page

On a machine with the fitted research assets, run the command below from the repository root and open [the printed example](http://127.0.0.1:8187/study?sample=print) in a local browser. The example loads the image and question. **Ask** runs the model. The reader binds to the loopback interface and keeps a single open page shared by browser tabs. Replacing the page clears the previous session. Save a stream before changing pages to keep it.

```sh
python -m equisymbol.study --port 8187 \
  --manifest .local/stream-v1/visual-phrases/bound/model.json \
  --sha256 93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc \
  --cpu-proof 1c9cc5d35c753688fcbf8b0a0e7ba4ec443c36297c231a08c8691ad5b1d5e8e4 \
  --catalogue training
```

The research installation uses local weights and a local book collection. Omit `--catalogue training` to use the page interface without the collection. The [earlier offline kit](../../reading-kit/) has its own reading room. The browser record above identifies the installed version and its [one-core calculation](../cpu/).

1. In **Open a page**, choose an image of printed lines, typed text, native token IDs, a single glyph or a saved stream. The image reader estimates positions. Check the layout against the original if it joins or splits letters.
2. Choose **Find a passage** and ask about the source. **Originals** shows the actual evidence. **Write freely** can produce unsupported text. Check both kinds of answer against the source.
3. In **Glyphs**, choose one position. Replace a mark with another image. Ask the same question again, or restore the earlier reading. The [original](mark.png) and [changed](edited.png) views below show the same position.
4. In **Find in books**, the model selects a title from the question before opening an article. An available title can be wrong. This edition can display up to 8,192 marks, subject to a separate image and transfer budget. The measured reader takes at most 960 marks for page and question together. The question about *water* opened its article but exceeded that limit. The desk showed the source and returned no selection.

[![An unencoded drawing replaces a letter while the original letter remains visible in its own box](edited.png)](edited.png)

## What the test establishes

A Chromium session used 20,519,132 reader parameters and 8,688 additional title parameters. The test checked returned image bytes, mark order, native symbol addresses and stream reconstructions. It saved the edited page, restored the original, reopened the edited stream, and recovered a nine-mark selected answer as another page. The English picture yielded **The baker**. A short typed Chinese message and its token sequence both yielded **小陈**. The Chinese reply also reopened as a two-mark page. Free generation returned 15 marks whose meaning was ungraded. No book page appears in these screenshots.

These are familiar interaction examples. The [article comparison](../) reports held-out accuracy and the [calculation study](../cpu/) reports elapsed time. The browser record measures the complete test including setup and transfers, with one CPU core. Its elapsed time is unsuitable for estimating model latency.
