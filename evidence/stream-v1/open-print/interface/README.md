# Where a picture enters the language model

A reading and an image need not agree. In the [local viewer](http://127.0.0.1:8180/read?example=paper&sensor=scalar) the top sequence preserves each crop. The line beneath it shows proposed names. Selecting a position reveals the corresponding area of the input and a 384-value observation. Edit one observation and the name can change while the source stays intact. A position without a name is displayed as its picture.

[![A bilingual page and its automatic cuts in the browser](read.png)](raw.png)

On this rendered page the camera returned 152 positions. The spacing model removed one synthetic separator, leaving 151 positions. Moving the confidence slider to 100% exposed 140 image-only positions. In [the original run](browser.json) we copied the second observation into the first slot, downloaded the changed matrix, reverted, imported the saved matrix and reverted again. Only row one changed. Both reversions matched the original. The saved matrix carries the hash of its source and the optical alphabet. Try the separate [sheet of marks](http://127.0.0.1:8180/read?example=ink) for five positions without an exact name in a sequence of fifteen.

## Return the actual marks

The two example buttons fill a question and passage. The browser requests an answer from the model only when the reader runs it. Click any screenshot to enlarge it.

| [Chinese question, shape selector](http://127.0.0.1:8180/read?example=river&pointer=glyphs) | [Same question, full text scoring](http://127.0.0.1:8180/read?example=river&pointer=complete) |
| --- | --- |
| [![The visual selector returns the two original characters 东海](river-glyphs.png)](river-glyphs.png) | [![The larger system includes the source and the destination](river-complete.png)](river-complete.png) |

The short question asks where the Yangtze flows. The visual selector took the two original cells **东海**. The native language scorer returned 13 cells, **发源于青藏高原，流入东海。** It included the origin of the river too. [Both selectors](solar-glyphs.png) chose the four cells *Moon* for the [solar question](http://127.0.0.1:8180/read?example=solar&pointer=glyphs). All four returned streams matched the source cells in dimensions and RGBA and could be used as the next input. These examples were chosen to illustrate the interface. The [larger evaluation](../../visual-selection/attention/) reports accuracy.

## Use the same interface from Python

With the local models available, run these from the root of the repository. Choose a fresh output path on each run. `--scan` is an ordinary image with automatic cuts. `--frames` accepts lossless framed PNGs saved by the reader. `--stream` accepts a binary EQG file or a self-contained picture sheet exported by this project. Plain image input does not need a manually marked box.

```bash
python -m radial.read_glyphs --scan book.png --illustrated --output recovered
python -m radial.read_glyphs --stream recovered/source-visible.html --pictures-only --output again
python -m radial.read_glyphs --text '长江发源于青藏高原，流入东海。' \
    --question '长江流入哪里？' --model glyphs --output river
d=evidence/stream-v1/visual-selection/attention/transfer/examples
python -m radial.read_glyphs --frames "$d/solar-source-000.png" \
    --question-frames "$d/solar-question-000.png" --pictures-only --output eclipse
python -m radial.read_glyphs --text 'The river flows into the sea.' --task zh --output translated
```

Keep `answer.html` or the numbered answer frames for pixel-level re-entry. The summary `answer.png` scales cells for viewing. `--pictures-only` omits text and the EQG files from the output. The geometry and hashes in `reading.json` enable verification. A generation task can still use codes internally. `--task quote --model glyphs` uses shape observations to select a span and returns the original pixels. `--task ask --model own` writes an answer with the native decoder. If its input contains nameless illustrations, it uses the separately trained illustration adapter.

## How far the claim goes

[Fourteen fresh processes](commands.json) reproduced the four browser selections, both page readings and a full visual round trip through EQG, HTML and framed pixels. The browser and command tests also checked an output comprising the fifteen original cells in the example sheet. The browser receipt records all sources at the time of the test. The first command check exposed a duplicate stop field in the full-quotation serializer. The [final check](../../../../research/check_stream_glyph_command.py) authenticates the earlier file, checks the corrected serializer and compares both sets of outputs.

Free generation remains substantially weaker than selection. With the same English passage the native generator answered *sun*. With no passage its attempted explanation of eclipses was incorrect and reached the limit of 64 actions. It wrote **东海。** on the Chinese passage. In translation it rendered *The river flows into the sea.* as **河流流入海洋** and omitted the explicit reference to Chinese in **我们正在学习汉字。** On the open sheet a question about the drawings produced four picture positions mixed with a fragment of English. Physical return, accurate reading and understanding are separate results.

The [camera comparison and inline-image study](../) include the missed drawings, the false proposals and the cost of retaining all alternatives.
