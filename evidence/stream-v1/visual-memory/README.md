# A portable memory of where the reader looked

Across **7,412** recorded follow-ups, a 16-bit image of the reader’s attention occupied 3.38 MB instead of 89.06 MB. It preserved every decision. In a separate CPU replay the browser format kept the answer pixels on **144 of 144** requests. The median complete bookmark occupied 2,278.5 bytes.

[Plan](protocol.md) · [Focus calculation](../../../equisymbol/focus_strip.py) · [Bookmark](../../../equisymbol/visual_memory.py) · [Lean](../../../research/formal/VisualMemory.lean) · [Kernel check](kernel.json)

## What crosses the boundary

The reader carries two kinds of evidence. Its question stream ends with the latest request. The beginning can include the previous question and a space, within a total of 256 marks. The second field is a one-pixel-high image with one column for every position on the page. The amount of ink at a column describes the model's attention to that position. The interface lets a reader inspect this estimate. A dark column can mark the wrong word.

An independent client needs the same page and model. The bookmark contains the question packet, suffix length, focus image, page and reader identifiers and integrity checks. Neither past answers nor any reference answers enter it. A client should keep it private. The integrity checks protect against using a different page or damaging the file. They cannot establish who wrote it.

## Why the handoff is bounded

Motion forms a distribution from the first column of the current page scores. Its dependence on earlier turns passes through the visual query. In a separate calculation the **preceding** distribution changes the preference for each starting mark. It affects neither the current distribution sent forward nor the choice among endpoints for a fixed start. The last combined query can therefore reconstruct the preceding distribution exactly on the same implementation, even after many questions. Keeping only its suffix can lose information.

Let $p_i$ be that preceding mass, $P_i$ its cumulative sum and $K=2^b-1$. For a $b$-bit image, round $K P_i$ to the nearest integer with upward ties. Adjacent differences are nonnegative and sum to $K$. Set the displayed intensity to $K$ minus each difference. For any displacement weights $v_i$,

$$
\left|\sum_i (p_i-\widehat p_i)v_i\right|
\leq \frac{1}{2K}\sum_{i=1}^{n-1}|v_i-v_{i+1}|.
$$

Summation by parts gives this bound because both final cumulative masses are one. A long region of constant weight costs no extra error. Divide both ends of the interval by the same finite-page normalization. After applying the visual scores, compare the lower bound for the proposed action with all competing upper bounds. Include each learned answer in that comparison. This controls the winner, without requiring equal probabilities.

The [proof](../../../research/formal/VisualMemory.lean) concerns real arithmetic. The binary64 implementation enlarges the numerator radius by $10^{-10}\max_i v_i$, requires a log gap greater than $10^{-7}$ and rejects extremes for full reconstruction. We independently compare interval containment at every archived position. This numerical test covers the recorded inputs.

## Recorded development scores

Of 7,483 later CoQA questions, 7,412 had all required distributions. The remaining 71 are outside the numerical comparison. Raw 64-bit focus values occupied 89,064,016 bytes. Both PNG totals include file headers. Replacing the previous question's contextual distribution with its isolated version changed 224 of 7,412 comparable decisions. All current scores stayed fixed.

| Focus image | PNG bytes | Raw / PNG | Changed before recovery | Certified | Wrong certificate | Largest probability change after certification |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8-bit | 995,141 | 89.499 | 1 | 7,315 (98.69%) | 0 | 2.381e-2 |
| 16-bit | 3,384,371 | 26.316 | 0 | 7,412 (100.00%) | 0 | 1.412e-4 |

The 8-bit image costs less. It changes one decision before the recovery step. The numerical check identifies that turn among the 97 that require a fresh calculation. All 7,412 decisions were separated at 16 bits. Both comparisons use the same attention estimates and displacement weights.

[Archive receipt](archive.json) · [Replay](../../../research/visual_memory/archive.py)

## Reading from one CPU

We used up to the first six questions of each of the first 24 original stories. The reader handled 144 of 144 requests on 24 pages. Each new request received the original page image. The comparison checks the returned glyphs, their source marks, the action, the preceding-question flag and both fields of the next state. Checks against uninterrupted reading agreed on 144 full reconstructions and 144 image handoffs. The two request paths returned identical streams and pixels on 144. Maximum changes in reported answer probability were 0.000e+0 and 4.992e-5 respectively.

| Quantity | Smallest | Median | Largest | Total |
| --- | ---: | ---: | ---: | ---: |
| Complete bookmark | 1,411 | 2,278.5 | 3,575 | 332,211 |
| Focus PNG | 103 | 420.5 | 1,032 | 63,504 |
| Raw question packet | 432 | 880 | 1,968 | 136,256 |
| Full focus | 6,592 | 12,552 | 15,480 | 1,670,880 |

These figures are bytes per reading, except for the totals. The bookmark includes checks and text-safe encoding. A smaller PNG need not make the complete state smaller than a naked probability vector.

The time for all 120 follow-ups includes opening and processing a fresh page, assembling the ink and signatures in memory and preparing the response in the application. Model loading (4.225 s), network transfer and browser drawing are outside.

| Follow-up in a fresh request | Median (ms) | Total (s) |
| --- | ---: | ---: |
| Image with check | 1323.087 | 146.814 |
| Recover full precision | 1583.366 | 182.081 |
| Only the last question | 1609.971 | 182.640 |

All 120 later questions met the separation condition in the 16-bit path. That path used 19.4% less total time than deliberately reconstructing attention. Keeping the complete combined query also mattered on these pages. The replay with only the preceding question disagreed once. Using the quantized distribution can still alter the reported confidence slightly. The installed reader therefore distinguishes the fast path and exact reconstruction.

Six negative tests challenged the page and model identifiers, field order, ink sum, question payload and completeness. [Application receipt](application.json) · [Request loop](../../../research/visual_memory/requests.py) · [Cross-device check](../../../research/visual_memory/browser.py)

The combined question can contain at most 256 marks. A first question needs no handoff. Save the original page with the bookmark so it can be matched to the attention image.

These checks concern keeping a reader's behavior across requests. They do not add accuracy observations to the [original study](../turn-memory/).
