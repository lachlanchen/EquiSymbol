# Asking for a sequence of historical forms

[Reading plan](protocol.md) · [Learning from question images](method.md) · [Complete scores](result.json) · [Browser](browser.json) · [Local reader](../../../equisymbol/character_history.py)

The writer can return a sequence of drawings from a captioned book. It has to find the right character, use the question to determine the direction, locate all the visible stages and stop. The pictures come directly from the chosen entry. A modern spelling of the right character cannot replace any of them.

## A change of direction

For each of 128 additional entries we asked twice in English and twice in Chinese, once in each direction. Each number below counts entries where **both** answers in that language contained all and only the correct drawings in order. Asking explicitly for drawings fixes the kind of response. It leaves the choice of entry and direction to the model.

| How the direction is read | English /128 | Chinese /128 | Both languages /128 |
|---|---:|---:|---:|
| Earlier convolutional reader, same heading check | 86 | 53 | 35 |
| Shared visual language reader trained on the action | 86 | 77 | 56 |
| Same reader also predicting a state of the typed question | 84 | 76 | 53 |

An [independent recount](recount.json) reproduced 120 tables, 30 paired intervals and the 24 original browser responses. The action model gained 49 and lost 25 language pairs against the convolutional reader. The difference was 9.38 percentage points, with a paired 95% interval of 3.91 to 14.84 resampling characters. Resampling the 16 wording groups instead gave −2.34 to 20.70 points. The change is less certain for a new way of asking the question. The extra prediction objective changed the score by −1.17 points (−3.52 to 1.17) against action training alone. We retained the action model for explicit drawings.

Moving the rows or removing a stage left the action model at 86 and 77 successful pairs when we required the resulting page's own answer. With hidden captions it succeeded on zero pairs. It found the right heading for 460 of 512 questions and returned a fully correct answer on 397. Supplying the true page raised the pair counts to 92 and 86. These results test reading the conventional order in this collection. They give no evidence for inferring a date from the appearance of a previously unknown inscription.

## When to ask for a drawing

Automatic switching failed. The model diverted 57 of 256 other requests and 56 of 512 requests about a sign, exceeding the prespecified 5% limit on each group. The three other groups lost 1 of 384 word queries, 0 of 512 fact queries and 26 of 1,483 general queries to the drawing operation. We did not grade the alternative answers on these controls. The released interface waits for an explicit request to return forms.

In the [browser comparison](browser.md) the action reader answered 23 of the 24 questions, including both about 水. All 23 downloads matched the actual source rectangles in the required order. One entry was unavailable. Eleven of twelve previously demonstrated characters passed in both directions. Those familiar requests serve as regressions. For the first question, returning its saved glyphs, a picture of them, native token IDs or Qwen token IDs reproduced the same visual question and answer as typing. The writer then received the returned glyphs as a page. The first browser attempt could not recover a streaming response from Chromium's cache. The completed replay copied the browser response during the original read without sending a second request.

## Try it with the local books

Use the workstation installation with the expanded collection and fitted local reader. This collection and its book images are not part of the public download. The [public reader](../../../READING.md) accepts typed questions, uploaded pages and saved glyphs without this collection.

```sh
python -m equisymbol.character_history --device 0
```

Check **Ask for drawings from my books**. Type `我想看看水字从早到晚的字形演变。` and choose **Show forms**. With the download open, the source and the ordered reply can be compared. Keep the box clear to use the ordinary reader. To save the same turn in a new directory use

```sh
python -m equisymbol.character_history --device 0 --text '我想看看水字从早到晚的字形演变。' --out water
```

A [fresh run](single.json) of this command returned the same six original drawings of 水, byte for byte, as the browser.

Use `--image`, `--tokens` or `--glyphs` in place of `--text`. The reply in `answer.eqg` contains the selected images. The entry, individual source positions, learned decision and source credits are separate. A missing entry yields a status record without an invented answer.

## Training and cost

The [source checks](prepared.json) found no shared normalized question or photograph across fitting and evaluation. We obtained [visual states](projection.json) for 20,480 training pictures with one frozen reader, with typed counterparts for the auxiliary loss. Both [fits](fit.json) made 1,280 updates each in 16 passes. The action head optimised 2,098,179 weights, using 8,425,876 bytes for the saved state including normalization statistics. The retained system still needs the vision and language weights, the heading reader, the collection and the caption reader.

One RTX 4090 D took 275 seconds for projection, 6.2 seconds for the two fits and 391 seconds for the [4,171 question readings](routing.json). Producing the [book replies](freeze.json) took another 35 seconds on a CPU. The browser median for the subsequent known questions was 0.234 seconds with a warm reader. Whole-board energy includes other activity during each interval. These measurements do not compare against another language model at matched quality.
