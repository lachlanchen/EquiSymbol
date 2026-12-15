# Can the ink on both sides of a missing answer help a reader?

The [moving-window reader](../) uses exact matches of length 1, 2, 4, 8 and 16 at individual sites. It can tell that two runs on a page occur in the question, but those flags lose the order of their occurrences in the question. In a short software check, the English question about Tom selected the phrase containing Lee. Switching the name made it select the other phrase. A Chinese request about 小明 selected the entire eighteen-cell input. Retain both failures as development observations.

A proposal on a page has two *exterior* neighbours. When the question repeats material on both sides, can we measure whether those neighbours agree on the missing interval? This builds on [local sequence alignment](https://doi.org/10.1016/0022-2836(81)90087-5) and [exact question matches in extractive reading](https://aclanthology.org/P17-1171/). The specific intervention is a pair of fields indexed by possible answer boundaries. Each measures the **best pair of ordered exterior matches across any legal answer gap**. All measurements are on equality of the original visual rectangles. No alphabet, word splitter or translated version enters them.

## Score once for every possible boundary

Write a question as \(q_0,\ldots,q_{m-1}\) and the passage as \(p_0,\ldots,p_{n-1}\). At a point \((i,j)\) with \(q_i=p_j\), let \(L(i,j)\) be the maximum score of a nonempty chain ending there. Both coordinates strictly increase. Each equality is worth four points. Charge \(d\) per skipped position on either axis between consecutive matches. The beginning and end are free. Compute \(R\) in reverse. Use each of \(d=0,2,8\). Missing endpoints are ineligible. The maximum over an empty set reported to the reader is zero.

For each passage cell \(s\), report five integers per penalty.

* Best chain ending immediately before \(s\).
* Best chain beginning immediately after \(s\).
* Best ordinary chain through \(s\), namely \(\max_i [L(i,s)+R(i,s)-4]\) over actual matches.
* Best bridge starting its omitted interval at \(s\), namely
  \[
  \max_{1\le t-s\le96,\ i<k} L(i,s-1)+R(k,t).
  \]
* Best bridge whose last omitted cell is \(s\), by the same construction on the reversed pair.

A bridge leaves a nonempty, bounded gap in the passage and can omit zero or more glyphs of the question between its two anchors. Neither gap is charged. Only actual matches can serve as anchors. In every column map the nonnegative integer \(v\) to the closest integer to \(255v/(32+v)\), with half ties rounded up. The new question-side values are zero. Query erasure removes all matches, including in these fields.

Within the prefix ending at \((i,j)\), store the best earlier chain, decayed by \(d\) for each skipped site on the two axes. This gives a constant number of operations per rectangle for \(L\) and \(R\). For a fixed \(s,k\), the best left anchor is a prefix maximum ending at \(i<k\). For each \(k\), a monotone queue across the passage gives the best right anchor for the next 96 possible cells. Joining the two computes all starts in \(O(mn)\) time. Mirror for ends. Check every returned value against explicit chain and gap enumeration on small inputs, including absent matches, ties, gaps at the width limit and bijective relabelling. Test that a crossing pair alone is inadmissible.

## One learned map

Map the 15 columns into the existing 18 visual layout channels through one bias-free, zero-initialized matrix. Add this to the original measurements before their common scaling. Keep the early and late projections and the entire reading kernel. The result has 381,936 learned parameters, including all 270 new coefficients, compared with 381,666 in the [More control](../parallel/plan.md) and 40,566,178 in the larger reader. Count the alignment work, physical measurements and returned pixels separately from the parameter count. A compression factor does not imply a speedup.

* **Ordered** is the primary model.
* **Unrestricted** trains from the identical start with the same 15 columns, but the two bridge columns drop the \(i<k\) condition. Both anchors are still required. The other three fields at every penalty are identical.
* **More** is the separately trained original, without this intervention.

Use exactly the original More schedule, 14,830 updates, training and source exclusions, full shifted starting weights, learning rate, optimizer and order. Keep only the terminal model for each comparison. No exposure to artificial short requests in these fits. Prepare physical measurements on the authenticated training palettes only. Bind the build and both training courses before the first optimization step. A preparation or fit is limited to one hour, 14 GiB host memory, zero swap and at most two CPU cores. A fit uses one RTX 4090-class device with at most 18 GiB allocated. Keep a progress checkpoint and stop on any arithmetic or corpus check failure.

## Decisions

Use all 903 of the existing current MLQA questions and the full 2,380 XQuAD questions with the [same long-page protocol](../innovation/evaluation.md). Preserve all existing failures. Collect each answer with its original and its erased question for all three models on every eligible input. Report a fourth diagnostic, substituting unrestricted features in the fitted Ordered reader. Do not compare new erased inputs to the wrong control. Reuse the original large-reader grades on identical inputs only. Keep source and reply contents private. Compare intervals, original pixels and exact answer grades separately.

For a reading gain require positive paired 95% lower limits against More in **both** MLQA languages. For an ordering gain also require positive lower limits against Unrestricted in both. For matching the larger reader require each lower limit above −3 percentage points. Resample original article families with replacement 10,000 times, PCG64 seed 854127. Treat XQuAD as a separate repeated check. Record all results even if the criteria fail. Do not promote a model based on the short illustration. Keep the portable reader unchanged on a failed gain. Require independent CPU measurements and native pixel parity before any later release. These are repeatedly inspected sets. They do not establish independent replication or general comprehension.
