# Keep the middle of a line

On a page of *Word Origins* a missed cut at one end of a line can prevent the model from learning from its middle. `paired` keeps a pair of individual cells if their intersection over union along the line reaches 60%. It then compares runs left over between those pairs. Chunks break at a gap in the original ink. The reader sees the colours at full resolution in both views.

```python
from pathlib import Path
from radial.ilm.paper import BookInput
from radial.ilm.fragments import paired

page = BookInput().scan(Path("page.jpg").read_bytes())
for phase, rate, ends in paired(page):
    # Each pair of cumulative ends delimits one shared physical region.
    assert ends[-1] == (len(phase), len(rate))
```

Overlap above half places the centre of each interval strictly inside its partner. Disjoint intervals in a second reading therefore cannot both qualify, and accepted pairs preserve order. A scan with two advancing indices finds all individual pairs in linear time. The [Lean proofs](../../../../../research/formal/LocalInk.lean) and [audit](theory.json) cover the geometric claims. [Executable checks](../../../../../tests/test_ilm_fragments.py) compare the two scans against all pairs of 375 small partitions.

## What could be paired individually

A hit requires **one cell from each reading containing exactly the same single reference centre**. The denominator includes every annotated mark on the page. The table gives equal weight to each page. The last column compares local pairing with the earlier quarter-cell rule in percentage points, with 95% intervals from 10,000 resamples of source leaves.

| Test material | Pages | Quarter-cell | By index | Equal counts only | Interior cuts | Local | Local gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 33 | 83.70% | 99.44% | 97.73% | 90.50% | 96.11% | +12.41 [10.91, 13.95] |
| Japanese | 68 | 84.71% | 94.54% | 92.11% | 85.18% | 91.64% | +6.93 [5.95, 7.90] |
| Chinese horizontal | 60 | 29.59% | 38.64% | 24.34% | 29.59% | 40.91% | +11.32 [10.09, 12.59] |
| Chinese vertical | 60 | 94.94% | 98.43% | 96.81% | 95.67% | 97.82% | +2.88 [0.48, 5.93] |

Pairing by index still found more individuals on three panels. It also paired inconsistent marks more often. Among all groups touching a reference, disagreement for index and local pairing was 0.583% and 0.003% in English, 3.09% and 0.48% in Japanese, 45.73% and 10.11% for horizontal Chinese and 1.18% and 0.36% for vertical Chinese. The quarter-cell rule had fewer conflicts than local pairing in all four. For horizontal Chinese its larger groups covered every reference, but only 29.59% individually. Local pairing covered 82.44% when larger groups also counted.

The [specified criteria](protocol.md) passed. Local pairing remains an option for learning detail. For consistent blocks use [the original rule](../). This follow-up reused all 287 pages after the first results were known. The English annotations cover indexed lines and the Japanese references are printing blocks. These measurements establish geometric correspondence only. They cannot establish recognition, answer accuracy or improvement after training.

The [recount](../../../../../research/measure_ilm_fragments.py) reproduced the four original controls from the sealed boxes before comparing the two additional rules. It took 8.55 seconds on one core with 435,761,152 peak cgroup bytes and zero swap. The [results](result.json) include both development panels, the exact-cut control, retained fractions, counts and intervals. The [page ledger](pages.jsonl.gz) contains counts and hashes. Source pages remain private.
