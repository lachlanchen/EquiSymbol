# Deciding what to draw before reading a code

[Protocol](plan.md) · [Pixel index](index.json) · [Kernel check](../theory/visible.json) · [Python reader](../../../radial/stream_visible_decode.py)

The language network assigns a score to each possible spelling and to the source occurrences of drawings. Many actions can start with the same mark. With the 79.52M backbone **7,467 actions share one first mark**. In the larger partner's alphabet the largest group has **53,021 actions**. An image can therefore have high probability when no single word beginning with it wins.

The output layer shows the next possible marks before choosing a feedback address. For a painted prefix, it sums the masses of the leaves that continue with each mark. A second value keeps the highest leaf probability in each group. The two numbers answer different questions. A fork with two options of mass 0.3 each leads over a fork with a single option of mass 0.4 by total mass, but loses by best continuation. Multiplying the conditional probabilities along a path including its delimiter recovers the leaf probability. This calculation conditions on the network's actual previous actions.

[Five checked results in Lean](../../../research/formal/VisibleLaw.lean) establish outgoing normalization, the path product, preservation of the best descendant under recursive selection and a strict reversal. They concern exact arithmetic. The [numerical check](../../../research/check_stream_visible_law.py) traverses the two pixel alphabets and tests distributions including a repeated photograph and a drawing indistinguishable from a lexical mark. These distributions test the algorithm. Language performance requires trained predictions.

| Index | Native | Assisted |
|---|---:|---:|
| Ordinary actions recovered | 16,368 | 151,643 |
| Permitted stops | 1 | 2 |
| Marks across ordinary spellings | 73,719 | 774,103 |
| Distinct marks | 4,125 | 17,957 |
| First marks shared by several actions | 147 | 3,109 |
| Arrays and packed pixels, bytes | 1,367,128 | 7,661,648 |
| Tests matching flat maximum | 256/256 | 256/256 |
| Tests where local mass changed the result | 74/256 | 79/256 |

The maximum absolute conditional log probability discrepancy was below 9 × 10⁻¹⁴ nats. Every action survived unlabelled visual recovery and the equal-distance carrier. The memory figures exclude Python objects and the language weights. The index adds no learned parameters. Both lexical tables are still needed.

## Running the trained writers

On the [first eight repeated illustrated families](../glyph-dialogue/single-request.md) each model received 32 questions, one at a time with its source article. The [independent pixel readback](result.json) found identical actions, stops, image addresses and final visible replies for all three policies on each model. Both writers passed the illustrated test on 30 of 32 requests. This small test shows how to intervene without changing ordinary behavior. It gives no language-quality gain.

| Writer | Ordinary | Best path | Highest local mass | Actions through best path | Source images |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Compact](native.json) | 1.063 s | 1.165 s | 1.164 s | 2,876 | 64 |
| [Native sensors with Qwen language](small.json) | 2.492 s | 2.779 s | 2.727 s | 2,357 | 65 |

Times are median wall seconds on one RTX 4090 D per supplied question, including prompt readback. The two visual rules made the same choice at all 7,456 compact and 7,340 assisted forks on the best paths. On the first request we conditioned the first output on the last distinct drawing in the input. Both models returned the exact image. Subsequent actions changed for the assisted model only. The interventions received no accuracy credit.

The [original checker](../../../research/check_stream_visible_replies.py) stopped before writing a grade. It compared a tuple of reconstructed addresses with a list read from JSON. The [recount](../../../research/recount_stream_visible.py) compares the same integers as lists and checks the comparison code against the original. All original weights, outputs, criteria and bindings were retained. The desk also [checks the article's drawings](source/) against the mounted edition. Both operations are independent of generation.

## Read, intervene and export

With the verified local model files installed, run the following from the repository root.

    python -m radial.stream_visible_decode --consult '山怎么读？请展示甲骨文和金文。' --out reply
    python -m radial.stream_visible_decode --file page.eqg 'What do the pictures show?' --out from-page

The first command asks the native model for a title and uses the returned entry. A missing title can fail. The second supplies an editable stream. A PNG or scan can go in the same place. For the smaller assisted adapter use `--mode small --fit SHA256` with the terminal [fit receipt](../glyph-dialogue/). Add `--device cuda` to run on a GPU. The default follows the highest complete leaf. The experimental `--policy mass` makes local conditional choices.

* `actions-1.png` and subsequent sheets are exact unlabelled action spellings. A double rail marks an unfinished byte.
* `answer-1.png` and subsequent sheets join adjacent fragments. A copied photograph keeps its geometry, colour and alpha. When the answer has visible ink, `answer.eqg` carries those pixels through the native alphabet.
* `reply.json` records the interpretation, boundary decisions, edits, stop and physical hash at each step. A U+FFFC placeholder in plain text refers to a picture only when an image action was actually returned. Check the pixel sheets and the list of copied addresses.

The reader can use the ink without projecting it to text.

```python
from radial.stream_visible_decode import Writer

model = Writer.load()
try:
    def view(step, prefix, menu):
        if step == 0 and not prefix:
            for edge, log_probability in menu.top(3):
                print(edge.digest(), log_probability)
                # An edge can also be an invisible delimiter or a stop.
                if edge.cell is not None:
                    edge.cell.original().save(edge.digest() + ".png")

    result = model("山的字形是怎么演变的？", consult=True, visit=view)
    pages = list(result.visual.pages())
finally:
    model.agent.close()
```

The callback can return a physical `Edge` to select an available branch. It cannot supply an internal role or a stop. A second callback, `output(step, impression)`, receives the complete anonymous marks before the spelling is read into the next language state. A new photograph first enters the request's bank as an input. The writer can quote that original even without a transcription. It has no brush for inventing a historically correct unseen form.

## Looking inside a real answer

Start the [desk](../desk/) with `--visible-marks` alongside `--illustrated`
or `--glyph-chat small`. Choose the output path in the decoding settings.
On the research workstation [this view](http://127.0.0.1:8180/?mode=reference&ink=path)
opens the independent reader. Every printable decision streams to the page
as an anonymous image before the reader recovers the feedback code. Open
**Before text encoding** to save that stream, inspect competing first
marks or condition the remaining answer on a different mark. Small dots
indicate boundaries, which never add punctuation to the answer.

The desk replays the original request when a mark is changed. It checks
the input, camera policy, history, model version and every preceding
choice. It offers up to four high-mass options and the best path. Selecting
a stop or supplying a token number is disallowed. Alternative continuations
carry an edit label. A model response can still be inaccurate even when
all the feedback codes agree with the displayed pixels.

In a [browser check](browser.json) we asked for the pronunciation,
early forms and origin of 山. The native writer returned 72 cells including
two original drawings, in 40 actions and 112 decisions including boundaries.
Changing the first picture decision by hand led to a 76-cell reply.
Removing the edit restored the first answer byte for byte at the level of
the visible rectangles. Supplying the full retrieved article reproduced it too.

We then replaced one rectangle in that article with an
[unlabelled seal photograph](https://github.com/lachlanchen/ImagizedLanguageModel/blob/main/references/evidence/seal_radical_assessment/specimens/33ebc1b6696e0f1685fa352682c7533b9e7a58826f803f3f2df634661fd89b2f.jpg).
The caller supplied no reading for the replacement. The first image in
the answer changed to the exact 144 by 195 pixel photograph. Every other
rectangle and all the text stayed fixed. This illustrates a failure as
well as a capability. A correct pointer to the supplied caption can
propagate a false attribution. The original English component note also
falls short of a historical account. The demonstration is a repeated
question and has no independent accuracy score.

The [recount](../../../research/verify_stream_visible_desk.py) checks
the five private event streams, early previews, coordinates, complete
image bytes, probabilities and saved files. A display error in the first
browser run assumed the older response schema. We fixed it before recording
the five runs. The first successful query took 11.48 seconds after input
inspection on a shared CPU. This time includes article handling and display
preparation. The workstation also ran a training job.
