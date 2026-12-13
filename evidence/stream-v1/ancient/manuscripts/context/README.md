# A question answered with the original ink

A second page supplies a sample of a sign. Without a transcription of
either page, the reader gets three separate requests in English or
Chinese. It is asked for the printing immediately before the matching
sign, the sign itself, or the printing immediately after it. The answer
has to reproduce one crop from the target page with identical dimensions
and pixels and then stop. Extra text, another shape for the same reading
and failure to recover a required location all count as errors.

On 888 test signs the model gave **both neighboring images correctly
705 times** using automatically detected locations. We also counted each
requested picture separately. Of the 584 answers whose reference
characters lay outside the 21,760-character recognition bank, **468
were returned exactly**. This includes questions about the sign
itself. Membership in a recognition bank differs from assignment of a
Unicode code point. These results measure visual reference and order.
They do not establish a reading, pronunciation or meaning.

## Results

| Scan and cue | Before and after | All three |
|---|---:|---:|
| Annotated boxes, repeated crop | 888 | 888 |
| Automatic boxes, repeated crop | 866 | 866 |
| Annotated boxes, other page | 727 | 726 |
| Automatic boxes, other page | 705 | 703 |

Each row uses the same 888 positions. On the last row 878 had both
neighboring locations and 876 had all three in the order-preserving match
to the annotations. For a target aligned to an automatic rectangle the
required output is the exact crop at that rectangle. The alternate query
is a separate annotated crop of the same label from another page in the
same work. Only the target page went through automatic segmentation in
this comparison. Queries were unique within the target page and sampled
by a fixed ranking. Repetitions and absent signs pose a different problem.

| Reader with automatic boxes and the other-page cue | Before | Match | After | Both neighbors |
|---|---:|---:|---:|---:|
| Earlier interleaved writer | 0 | 0 | 0 | 0 |
| Continued on the same questions | 2 | 3 | 2 | 0 |
| Learned displacement | 711 | 719 | 715 | 705 |
| Original encoder given direction | 532 | 537 | 534 | 529 |
| Handwriting encoder given direction | 707 | 715 | 709 | 701 |

The last two controls were told exactly which image to seek and which
direction to move. The language model received neither instruction as
a flag. Its performance was close to that of the stronger directed
control. Their difference, averaging the three books equally, was
+0.58 percentage points (95% paired interval 0 to +1.39). Displacement passed both [specified tests](plan.md) for release
and for a contribution over conventional continuation. The conventional continuation failed its release test.

The language-conditioned reader returned both neighbors for 350/444
English and 355/444 Chinese questions. It succeeded on 144/180 pairs
with a query outside the recognition bank. Across the three eligible
works it succeeded on 132/176, 502/568 and 71/144. Equal weighting
of works gives 70.9%, compared with 79.4% pooled. The fourth held work
had a single page and could supply no other-page example. We drew eight
positions on each of the other 111 pages, excluding actual appearances
from the training bank. These few works, the selected signs and the
fixed question families limit generalization. The intervals in
[the results](result.json) resample works 10,000 times.

## What distinguishes the two fits

The same 79.52M backbone attends to visible drawings and typed words.
The [router](../../../handwriting/pairing/routing/) compares each picture
only with earlier pictures and can choose no match. The new
[output layer](../../../../../radial/stream_neighbor.py) learns which
comparison to use and how much mass to move by each offset from −2 to
+2. Mass with no destination goes back to the conventional predictor.
A balanced Walsh field carries the position scores. The model can
choose an ordinary word, a page image or a stop. If several locations
carry identical pixels their probabilities add. The
[proof](../../../../../research/formal/StreamNeighbor.lean) gives
normalization and a lower bound on retained mass for each set of aliases.
Neither result implies a correct answer.

* The [fit inventory](enrollment.json) contains 8,785 eligible training
  pairs including 1,618 cues outside the optical bank. The
  [schedule](training.json) gives each arm 98,304 questions, 18,145,196
  learning positions and 196,608 supervised image and stop decisions.
  Each fit used one RTX 4090 D and 4,096 updates of the adapter.
* The [ordinary continuation](continue.json) trained 1,234,177 parameters
  in 201.5 s. [Displacement](displace.json) trained 1,299,463 in
  215.0 s. The extra 65,286 parameters alter the picture distribution.
  The two visual encoders and language backbone are shared. Peak GPU
  allocation was 4.26 GB or less per process.
* A separate eight-row test used 107 tables with annotated crops.
  The same gate without the new displacement layer scored 769/856 versus
  726 for equal attention, 562 for the original encoder and 772 for
  the handwriting encoder. The continuous-page result concerns an
  instruction to find a neighbor, a different task.
* [Source rules](material.md), [query registration](questions.json),
  [complete reply seal](freeze.json) and [independent replay](verification.json)
  document the frozen comparisons. Images, individual answers, source
  labels and positions remain local. The prior [detector comparison](../)
  retains its failed standalone criterion.

## Read a page

On a local installation with these checkpoints, use the
[page reader](../../../../../radial/stream_page_writer.py) with a full
vertical scan and a separate sign. The `@` marks the picture position
in arbitrary typed text. It does not encode an operation.

```sh
python -m radial.stream_page_writer leaf.png --cue another.png \
  --ask '把书里@前一个字抄给我。' --out first
python -m radial.stream_page_writer first/page.eqg \
  --question-ink first/question.eqg --out again
```

Use `--at 25` to use the 26th detected sign, or add `--other leaf2.png`
to get that position from a different complete page. `--typed 字` uses
a printed query instead. These input options have different visual
conditions from the table above. The output includes a readable PNG
for each emitted picture, the ordered page, the query and the model
reply in .eqg, and the full numeric trace. `--offset 25 --nats 8`
edits the first picture field. The trace identifies edited responses.
The page, question and output must fit in 1,024 model positions.

The [single-core replay](cpu.json) used the first eligible page in each
work with both repeated and alternate queries. Three requests lacked a
repeated query after detection. The 141 executed requests gave the same
actions as the GPU in both direct and eight-bit modes, including all
20 wrong answers. Including omissions, both modes got 121/144. Median
time per executed request after page cutting was 1.65 s and 1.57 s.
The [replay code](../../../../../research/replay_stream_page_writer.py)
also checks the intermediate stream and output positions. Packing the
language weights does not remove the cost of reading the page images.

Hán-Nôm annotations by Albert Errickson, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [source](https://huggingface.co/datasets/Aerbote88/nom-ocr-data/blob/e1a8556de738a7d3262152429594b036fc854996/README.md)
credits the National Library of Vietnam, Thắng Nghiêm Temple in Hà Nội
and Phổ Nhân Temple in Hưng Yên, digitization by the Vietnamese Nôm
Preservation Foundation and digital stewardship by Columbia University
Libraries. We used the scans to make crops and recoded the annotations
as physical questions. Earlier [handwriting terms](../../../handwriting/recognition/)
apply, including noncommercial research only.

The [interactive reader](reuse/) can keep optical features in the browser. Reuse saved time on all three leaves combined, with the same 141 action sequences and answer pixels.

The Chinese handwriting data set is provided by Dept. EECS, Southern Taiwan University of Science and Technology. We wish to express our gratitude for their contribution.
本論文所使用之中文手寫字集，由南臺科技大學電子系所提供，謹此一併感謝。
