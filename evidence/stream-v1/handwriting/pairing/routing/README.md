# Which earlier drawing matches this sign?

The table contains eight illustrated pairs. The question points to a
different drawing of one key. A correct answer returns the original
image beside that key, pixel for pixel, and stops. The drawing can
lack a code point. A second question can move the value to another
row without changing how any of the eight keys look.

The [previous comparison](../) revealed a trade-off. One visual
encoder read Chinese handwriting well and the other did better on
Omniglot. A small network can combine their attention to preserve
most of the stronger result in each collection.

| Second drawing | Questions | Original | Brush | Equal weights | Learned weights |
|---|---:|---:|---:|---:|---:|
| STUST | 2,048 | 723 | 1,872 | 1,681 | 1,872 |
| Omniglot | 1,280 | 1,208 | 1,110 | 1,194 | 1,205 |
| Bei | 512 | 251 | 402 | 358 | 400 |
| Tie | 512 | 231 | 359 | 311 | 359 |
| History | 512 | 236 | 365 | 307 | 361 |
| Clay | 144 | 14 | 29 | 27 | 29 |

On STUST the learned mixture gained 209 answers and lost 18 against
equal weighting. Its advantage was 9.33 percentage points (95% paired
interval 7.96 to 10.74, 256 tables). On Omniglot the counts were 19 and
8, or 0.86 points (0.08 to 1.72, 20 alphabets). Both meet the
[specified comparison](plan.md). These images informed the design
through the earlier failures. The [separately reserved pages](../../../ancient/manuscripts/context/)
test transfer. On their eight-row tables Brush scored 772/856 and
the learned mixture 769/856.

## What is learned

Each encoder assigns probabilities to earlier image positions and
a null. A network with 21,793 parameters uses the query appearance
and summaries of both distributions to choose the weight on Brush.
For weight *w*, the probability on a position is *(1 − w)p + wq*.
The weight lies between 0.01 and 0.99. The combined mass on any
position therefore stays above or equal to 1% of the stronger
probability, including the null. This bound concerns attention.
The language model can still choose a different drawing, spell an
answer or fail to stop. The [formal argument](../../../../../research/formal/StreamMatchRouter.lean)
also gives a circumstance where a query-dependent choice beats
every constant mixture.

The 79.52M language model, two encoders and image writer were held
fixed. The [fit](fit.json) used 1,048,576 draws and 8,192 updates
in 16.0 s on one RTX 4090 D, 25.7 s for the complete training job.
The gate file is 87,636 bytes. The system needs both encoders.
An early evaluation stopped on a precision check. A [change to
memory layout](alignment.md) preserved its tolerance. The final
[outputs](freeze.json), [scores](result.json) and [independent
recount](verification.json) include controls for moving, rotating
and repeating images and separate pictured reading tests.

## Single-request use

Run `python -m radial.stream_routed_writer --help` from the project
root on an installation with the native checkpoints. The
[reader](../../../../../radial/stream_routed_writer.py) accepts
an ordered .eqg page and an optional question containing ink.
Its trace separates the strongest visual comparison from the
selected output. The returned .eqg retains unseen drawings.

In the [CPU check](cpu.json) the first two tables of each source
supplied all 384 requests including controls. Direct inference
preserved all 384 action sequences. Packing the backbone to
eight bits retained 371 and changed the correct count from 299
to 298. Median warm time on one CPU core was 447 and 355 ms per
request, respectively. These timings cover individual test
requests and exclude restoration. The option is installed
separately from the original weights.

See the [image provenance and terms](../README.md) for each source.

The Chinese handwriting data set is provided by Dept. EECS, Southern Taiwan University of Science and Technology. We wish to express our gratitude for their contribution.
本論文所使用之中文手寫字集，由南臺科技大學電子系所提供，謹此一併感謝。
Use is limited to noncommercial research under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
