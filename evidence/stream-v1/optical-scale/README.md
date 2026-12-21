# Reading a page faster by changing the units

[Plan](protocol.md) · [Why the exponent matters](units.md) · [Timings](result.json) · [Recount](recount.json) · [Measurement code](../../../research/optical_scale/replay.py)

The same 64 page and question combinations took **26.21 seconds instead of 176.54** through serialization on one CPU core. All 64 replies match, down to the bytes of the proposed spelling and the original ink. The answer could still be wrong. This comparison measures the speed of reading with one frozen network.

## What changed?

The reader considers 28,534 alternatives for a mark. Very small contributions to the average can make a matrix product slow. For that product only, multiply the input weights by $2^{64}$ and divide the result by the same number. The code leaves the matching probabilities, normalizer and winning shape calculation untouched.

The [proof](../../../research/formal/OpticalScale.lean) uses the observed grid of the value table and the binary32 weight grid to bound intermediate magnitudes. A change of units can affect rounding. We checked 23,924 confidences, 407,101 probabilities of matching a mark in a question and 3,062,272 coordinates of averaged marks. All agreed exactly in this replay. The original and faster runs agreed on every quoted interval, crop, file and proposed reading.

## Time on one thread

Operation | Original s | Rescaled s | Speed ratio | Paired 95% limits
---|---:|---:|---:|---:
Optical calculation | 165.41 | 15.28 | 10.83× | 10.50–11.14
Through span selection | 173.27 | 22.79 | 7.60× | 7.40–7.82
Through file export | 176.54 | 26.21 | 6.74× | 6.52–6.96

Times accumulate down the computation, so the last row includes the two operations above it. The final step builds the original page, its proposed reading, the selected evidence and the proposed spelling in both PNG and EQG. It excludes writes to disk. On the Intel Core i9-14900K, median time through export per request fell from 3.219 to 0.478 seconds. Restoring the reader took 2.76 seconds and installing the new arithmetic took 0.021 seconds, both separate.

We replayed both questions on four articles in each collection, once in each of two fonts. We alternated which implementation went first. The intervals use 10,000 paired resamples of articles, preserving the four collections, both questions and both fonts. The total ratio compares sums of times. A different CPU, table or floating point mode may give another result.

Collection and print | Original s | Rescaled s | Speed ratio
---|---:|---:|---:
English news in sans | 33.93 | 4.40 | 7.71×
English news in serif | 34.17 | 4.52 | 7.57×
English reviews in sans | 36.52 | 4.66 | 7.84×
English reviews in serif | 36.21 | 4.99 | 7.26×
Chinese news in sans | 12.87 | 2.52 | 5.11×
Chinese news in serif | 12.60 | 2.69 | 4.68×
Chinese reviews in sans | 4.92 | 1.24 | 3.98×
Chinese reviews in serif | 5.32 | 1.19 | 4.46×

## Use the optical average

This code is for the [local twelve-block reader](../evidence-geometry/). It requires the original model directory. The public [8B reader](../shared-reader/) uses different weights and arithmetic.

```python
from pathlib import Path
import torch
from equisymbol import optical_scale, read_quote
from equisymbol.quote_or_silence import System, DEEP, READER

torch.set_num_threads(1)
reader = System.load(DEEP, READER, device="cpu", capture=False)
previous = optical_scale.install(reader)
try:
    photo = Path("evidence/stream-v1/quote-or-silence/desk/notice/page.png")
    reply, files = read_quote.read(
        reader, "Where will the astronomy club meet?", photo.read_bytes()
    )
    read_quote.save("meeting", reply, files)
    print(reply["text"])
finally:
    reader.contraction = previous
```

Compare the result in `meeting/answer.png` with its reconstructed spelling in `meeting/spelling.png`. The [original notice](../quote-or-silence/desk/notice/page.png) says Room 207. The reader returned the correct crop and misspelt the zero as a capital O.

The [executable replay](../../../research/optical_scale/replay.py) shows both calls on identical inputs. Call `install` once on a frozen CPU reader. Its guards check the grid, range, precision and the current thread’s treatment of tiny inputs. The update affects that instance. It never changes the process-wide arithmetic mode.
