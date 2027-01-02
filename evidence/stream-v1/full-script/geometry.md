# How much of a reading is writable?

[Seven Lean results](../../../research/formal/FullScript.lean) · [Kernel receipt](kernel.json)

A question about a name might fail even though the camera has correctly drawn that name. This diagnostic counts the options available to the writer upstream of any language score. Count **locations**. A date printed five times represents five ways to point at its ink. This is different from counting distinct phrases or matching an answer key.

Let \(r_i\) indicate that cell \(i\) has a writing address. Let \(s_i\) be the length of the consecutive registered region starting at \(i\), with \(s_n=0\) at the right edge. Let \(B\) be the first width that forces a hard stop. The number of nonempty positions and widths that admit a naturally completed quotation is exactly

\[
s_i = r_i(1+s_{i+1}),\qquad
C_B = \sum_i \min(s_i, B-1).
\]

Every available run contains only registered marks. Conversely a sentence made entirely of registered marks can be written one mark at a time. At each prefix the [quotation rule](../answer-runs/geometry.md) retains its original location. The stop is always allowed and the cap permits that stop precisely for a prefix shorter than \(B\). This gives the formula, including overlapping matches and the case of a one-cell budget. If \(B\geq 2\), adding \(d\) registered cells increases the count by at least \(d\). Each of those cells itself becomes an eligible answer. Longer phrases can contribute many more.

The formalization proves singleton sufficiency and necessity, the exact width range for one suffix and two bounds on their sum. The [measurement](../../../research/full_script/capacity.py) compares the suffix sum with a count by contiguous blocks, checking all two-register relations through eight cells for multiple budgets. It uses \(B=128\) on the actual inputs and counts a repeated page once per question. The formula assumes arbitrary legal action choice. A greedy neural writer can still refuse or choose another phrase.

This is an additional description of the planned inventory experiment. It has no influence on the reader, the comparison set, checkpoint choice or adoption tests.
