# When can a reader stop comparing pages?

The reader needed 109 of 360 page checks to decide where to read in nine books. It gave the correct page **and** a complete accepted answer on 61 of 72 requests. Checking all five pages with the original rule gave 63. The two losses matter. The confidence interval allows a decline of almost seven percentage points, beyond the three points in the [study plan](protocol.md). The [client](../../../docs/ilm-client.md) keeps the full comparison.

## A ceiling on evidence

Several pages of a book can support the same answer. Suppose the two orders of an evidence question give a signed mean logit difference $m$. Write $L=\exp(m)$ for a nominal likelihood ratio. With probability $\rho$ a distractor carries evidence too. Replacing the distractor density $p_0$ by $(1-\rho)p_0+\rho p_1$ gives a ratio $L/(1-\rho+\rho L)$ bounded by $1/\rho$. This assumes an interpretation of the logits and a mixture weight. We have no calibration for either assumption. Reversing the letter assignment removes an additive letter bias common to both prompts. It need not remove other effects of word order.

Keep the original reciprocal search rank $1/j$ and set $\rho=1/16$. After division by the common ceiling, the score is

$$\frac{1}{j(1+15\exp(-m_j))}.$$

Every unopened rank after $k$ can score at most $1/(k+1)$. If the current winner meets the bound, the reader can stop. Its earlier rank breaks a tie. The [implementation](../../../equisymbol/document_eye/bounded_evidence.py) minimizes the negative log score using a nonnegative softplus. This preserves the stopping bound when its exponential underflows. The bound may certify the first page after one visit. It can also require every page.

A second result explains which mistakes to expect. With inverse likelihood $x_j$ and odds $q=(1-\rho)/\rho$, minimize $C_j(q)=j(1+qx_j)$. For $a<b$ and $0\le t<q$,

$$q(C_b(t)-C_a(t))=t(C_b(q)-C_a(q))+(q-t)(b-a).$$

If the earlier page won at $q$, it strictly beats the later one at $t$. Increasing the assumed contamination can only move the answer towards the front of the search order. The original rule minimizes $jx_j$. Its winner sets the last rank that can win under any positive contamination. These are exact comparisons over real numbers. [Lean source](../../../research/formal/BoundedEvidence.lean) and the [kernel record](kernel.json) cover 11 statements. Rebuild with `python -m research.check_stream_theory BoundedEvidence`.

## What changed in the books and reports

The experiment reused the [recorded page votes](../reading-evidence/) and the original questions. We knew the earlier results. We rendered 833 distinct document pages from the source files and verified their identities against all 920 candidate slots. We then froze 368 choices, one with each question and one with a different question at selection time. Every early choice matched an exhaustive evaluation of the bounded score at 48 decimal digits of precision. A second implementation used 60. The two losses in books arose from the change of score.

| Input and rule | Pages checked | Matched page | Answer | Both |
|---|---:|---:|---:|---:|
| Books, first suggestion | 0 | 54 | 55 | 52 |
| Books, full comparison | 360 | 66 | 64 | 63 |
| Books, bounded | 109 | 64 | 63 | 61 |
| Books, bounded with a different question | 351 | 27 | 32 | 26 |
| Reports, first suggestion | 0 | 63 | 36 | 29 |
| Reports, full comparison | 560 | 73 | 42 | 32 |
| Reports, bounded | 242 | 78 | 41 | 34 |
| Reports, bounded with a different question | 501 | 40 | 23 | 17 |

A check includes both letter orders. All methods start with the visual page search. Displacement changes only the question at page selection. The writer always receives the original question. All 325 distinct request and image combinations had archived answers. We recovered the glyphs, feedback and stop from each original call, covering 1,666 decisions. The 112 report requests include three inaccessible targets. An accepted answer can match without its annotated page. A match requires the same strict answer criterion as before.

| Bounded minus control for both, percentage points | Books | Reports |
|---|---:|---:|
| Full comparison | −2.78 [−6.94, 0.00] | +0.78 [−5.47, +6.25] |
| First suggestion | +12.50 [+5.56, +19.44] | +4.69 [+0.78, +9.38] |
| Different question | +48.61 [+36.11, +61.11] | +14.84 [+8.59, +21.88] |

The 95% intervals use 10,000 paired draws within each book or across 64 whole reports with equal weight per report. Three book selections and 15 report selections changed from the full comparison. Among those changes, books had no joint gains and two losses. Reports had four gains and two losses. Neither population qualified. An early stop with the true question was much more common. It took only one visit on 58 of 72 book requests, against one with displacement. Summing included calls from the archive gives a median 0.95 seconds per book question against 4.80 seconds before. This estimate excludes initial search, final writing, loading and client time.

[Decisions](order.json) · [Matched calls](write.json) · [Output verification](seal.json) · [Results](result.json) · [Independent recount](check.json)
