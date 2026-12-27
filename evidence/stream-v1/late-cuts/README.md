# When can the language reader start?

It can start when the optical model has located the **centres** of the marks. The boundaries are needed for the returned drawing. The contextual layers only require the sequence of visual vectors, so the CPU can cut the line while the GPU selects an answer.

## All returns, then the clock

The delayed cuts reproduced every decision, location, score, EQG stream and PNG on 1,100 intact forms and 2,200 erasures. An additional version with padded graph replay returned identical decisions and pictures, with 321 changed scores (largest absolute change 0.03844). This is empirical agreement on these forms.

| Reader on 128 photographs | Time (s) | Board energy (J) | Hits |
|---|---:|---:|---:|
| [Plane, previous run](../ink-span/cost.json) | 99.837 | 14,603.7 | 75 |
| [Whole interval](../whole-intervals/), ordinary | 1.498 | 259.4 | 71 |
| Same weights, concurrent cuts | 1.015 | 218.8 | 71 |
| Same weights, concurrent cuts with padded replay | 1.162 | 230.2 | 71 |

We timed individual calls from a decoded page through the end of the actual returned output. All three new paths saw each picture three times with the path order rotated. We used the middle total for each path, retaining all three totals in the [measurement](calls.json). All 384 timed returns for the concurrent path also matched, including scores. No model loading or file download is part of that time. The two studies used the same RTX 4090 D. The comparison with Plane reuses a previous clock. Board energy includes other activity.

The prespecified concurrent path cut elapsed time by 32.3%, a **1.48× speedup** over ordinary execution (paired document interval 1.39–1.59). Its median request took 7.10 ms. Padded replay missed the criterion for a reliable improvement over ordinary execution.

Against Plane the ratio of the summed times was 98.38 (91.11–105.73). On novels the ratio was 89.05 (81.44–96.42), on exams 105.89 (94.86–116.89). Both lower limits fell below 100. The underlying reader missed its quality criterion on exams. This evidence supports a faster implementation of a specific Chinese extraction task. It does not demonstrate a 100× general-purpose model.

## Run the research version

The [local research reader](../../../docs/quotation-reader.md) requires the signed scanner and whole-interval weights. In a single GPU process, load the model once and pass a labelled page in the study format. The customary layout uses horizontal 32-pixel strips. For independent pictures of the question and passage, or adaptive geometry, the reader falls back to ordinary scanning.

```python
from PIL import Image
from equisymbol.quotes import restore
from equisymbol.parallel_ink import Parallel
import torch

torch.set_num_threads(1)
torch.set_float32_matmul_precision("high")
net, manifest = restore("whole", "cuda", study=True)
read = Parallel(net)
with Image.open("form.png") as page:
    answer = read.read(page)
print(answer.record())
```

[Plan](plan.json) · [Profile](profile.json) · [First training probe](trial.json) · [Second probe](queued.json) · [Recount and intervals](result.json) · [Code](../../../research/late_cuts/)
