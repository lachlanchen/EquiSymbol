# Does a page need to know the question?

[Design](protocol.md) · [What can be predicted](learning.md) · [Paired grades](pairs.json) · [Measured execution](latency.json) · [Open a page in Python](retained.md)

**Keep the six-layer reader.** On the same images, separating the two inputs for three layers cost 18 and 17 spellings compared with a five-layer model that used the question immediately. Predicting shared and question-dependent representations gained two complete two-answer pairs and lost one in the first print. In the second it lost one with no gains.

## What the reader saw

The camera measured the same untranscribed page for each question. **Joint** could use question-dependent visual matches and full attention at every layer. **Page** could store three layers. Neither side could see the other side's marks, locations or matches until the last two layers. A change to a page invalidates the stored version. **Predict** also learned to anticipate the teacher's common state from the page and the difference between readings after the question arrived. This is a [representation prediction experiment](learning.md) with supervised answers and a fixed teacher.

The main comparison uses 128 English comments and 128 Chinese stories. Each of 256 pages receives two questions. A location requires both ends of the annotated span. Spelling tests the reading of the returned pictures. The final column for each print counts pages where both questions found their correct locations.

| Reader | Sans location /512 | Spelling /512 | Both /256 | Serif location /512 | Spelling /512 | Both /256 |
|---|---:|---:|---:|---:|---:|---:|
| Six layers (Bound) | 244 | 229 | 72 | 242 | 241 | 68 |
| Joint | 238 | 222 | 63 | 239 | 238 | 63 |
| Page | 217 | 204 | 58 | 222 | 221 | 54 |
| Predict | 218 | 205 | 59 | 220 | 219 | 53 |

Page gained 17 individual locations over Joint and lost 38 in sans. It gained 20 and lost 37 in serif. The paired spelling differences for Page minus Joint were −3.52 percentage points (95% interval −6.05 to −0.98) and −3.32 (−6.05 to −0.59). This comparison holds depth fixed. It includes both the separation of attention and the change in how and when the model receives matches and positions. Neither component can be singled out. Predict minus Page on both locations was +0.39 points (−0.78 to +1.56) and −0.39 (−1.17 to 0). Neither student met the [quality conditions](decision.json). Joint also missed the lower limits against Bound.

[All collections](fresh.json) include 37 further English and 64 German articles. A separate [recount](pairs.json) from the answer ledger reproduced 780 estimates and intervals exactly. The 10,000 draws resample articles within each collection, keeping the questions, methods and prints together. Each of the two primary collections carries equal weight.

## What the stored memory cost

The [cached execution](cached.json) of Page is a failed deployment test. Its 1,428 scans matched. The full comparison, including a probability tolerance of 0.00001, passed on just four calls. The largest probability change was 0.02354. The output pictures and the corresponding evidence changed together on 17 calls. These answers cannot inherit the ordinary grades. All 384 timed repeats reproduced the cached implementation's own records. Repetition alone would have missed the discrepancy.

Each timed session starts from PNG bytes, opens the page, then answers two questions in sequence. The [timing subset](latency.json) includes 32 bilingual sessions per print in each of three passes. The first reply includes opening. Times are in milliseconds. Component medians need not add to the median total.

| Print | Opening | First | Second | Session | Full pass | Qwen / Page session | Qwen / Page pass | Pass with both stops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sans | 3.41 | 4.75 | 1.21 | 5.96 | 182.72 | 49.0× | 106.3× | 53.7× |
| Serif | 3.41 | 4.67 | 1.16 | 5.73 | 199.26 | 74.4× | 118.8× | 61.5× |

The last column uses just the 24 and 23 sessions where the prefix-sharing generator ended both answers naturally. The [six-layer schedule](../reading-schedule/) was faster on both prints, at 4.82 and 4.93 ms per session. The new execution spends more than half the session opening the image. Only the full passes including capped generations give ratios above 100. With differences in both grades and answers, these figures do not establish an equivalent faster reader.

## Cost and scope

All three readers started from the same five of the six original layers. They saw 335,002 training questions per pass for three passes, with both questions from 45,842 paired articles kept together. Each ran 32,388 updates on one RTX 4090 D. Before export the training heads were removed. All 32 logits checks per reader agreed on CPU. Each [released system](release.json) has 15,598,940 floating coefficients and 3,145,728 learned assignments including perception, pen and optional spelling. Qwen3-VL-2B-Instruct has 2,127,532,032 parameters, 113.5 times this count. The package also uses 135,671,470 bytes of supporting data in addition to 65,541,488 bytes of parameters.

| Training | Time (s) | Peak device allocation (GiB) | Board energy (kJ) |
|---|---:|---:|---:|
| [Joint](joint.json) | 728.2 | 7.00 | — |
| [Page](page.json) | 763.6 | 7.07 | 219.8 |
| [Predict](predict.json) | 798.2 | 7.13 | 227.9 |

The board counters cover the measured training intervals and include other consumption on that GPU. Joint's boundary measurements failed. A separate [interior interval](joint-partial-energy.json) records 201.9 kJ over 688.8 s. No full-run estimate was imputed. This comparison omits prior training, CPU power and the cost of producing the frozen teacher.

The questions come from a [previously measured collection](../page-inquiries/). The reader points to at most 96 consecutive marks in the source. It cannot supply a fact from outside the picture. The generator can write unrestricted answers. The speed ratios are specific to these sequential, extractive requests and this hardware.
