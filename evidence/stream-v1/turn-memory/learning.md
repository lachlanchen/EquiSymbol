# Passing a distribution of attention between questions

Use the [source census](census.json) and [evaluation rule](protocol.md). This comparison adapts the same full visual backbone three times. It learns from the CoQA training release alone, starting from the previously trained Joint reader. Model selection and response thresholds do not use the 7,983 development answers.

## Three learners

Keep 7,104 training stories and 107,434 questions after screening. Replace each whitespace character by one space for physical address preservation. Current sees the present question. Words and Motion concatenate the preceding user question, one space and the present question. On first turns or when the sequence would exceed 256 marks, use just the present question. Only Motion uses a previous location posterior. The posterior on a turn is computed directly from this turn's input, independent of any location posterior it receives. Thus it carries information from up to two previous questions. No remembered response uses a reference label.

Use the same upper bound of 32 local views per training step and the same order and updates across fits. Shuffle whole stories, with a fixed seed and epoch, and pack adjacent turns chronologically. A continuation across batches recomputes its immediate predecessor with loss weight zero. Use the budget of the contextual question for planning even when the current-only input is shorter. Every eligible training turn has unit visit count per epoch. Train three full epochs with AdamW, norm clip 1, bfloat16 mixed precision and binary32 loss. Use the Joint cosine schedule with 6% warmup, peak step size 0.00002 for the body, 0.0002 for its decision layer and 0.0005 for the new projections. Normalize sums by 12 turns per step. Select the last weights. Confirm loss, gradient, ownership, initialization, exact visit counts, terminal state and restore. A failed computation is a failed run. No held scores before all primary and control emissions are sealed.

## Replies

Start with the original band of $96$ possible lengths per starting mark and its unique owner view. Let $w_v$ be the fraction of the page's possible start marks owned by view $v$. Let $a_v$ be its Joint strength. Let $p_v(i,l)$ be its softmax over valid intervals. Alongside these intervals allow the eight most frequent training answers with at least 128 normalized occurrences and a nonempty spelling of at most 96 marks. Use the official normalization and return the most frequent observed spelling, breaking count ties by UTF-8 bytes. Deliver this row from a fixed bank of physical strips. The bank also provides answers for questions with no quotable response.

Use the same three summaries as the Joint decision to predict eight log weights $b_{vc}$ and local displacement preferences. Assign an unnormalized weight $\sum_v w_v \exp b_{vc}$ to bank row $c$. The weight of an owned interval is $w_v\exp(a_v)p_v(i,l) M_t(i)$. Normalize once across both sets. Identical bank and source spellings with different routes remain separate visual actions. Select the highest-weight action. Ties favor page ink, then the earliest start, shortest length, then earlier bank row. No answer length, location or category is supplied to the model at test time.

## Moving the focus

A linear readout at each owned mark scores its contextual phrase. One page-wide softmax produces $P_t(j)$ over marks. Let $K_v(d)$ have boundaries at $-512,-256,-128,-64,-32,-16,0,16,32,64,128,256,512$ in $d=j-i$, with intervals closed on the left. Its coefficients are exponentials of bounded learned log preferences in $[-4,4]$, initialized to zero log preference. For Motion, use
\[
 M_t(i)=\frac{\sum_j P_{t-1}(j) K_v(j-i)}
                  {\sum_j K_v(j-i)/N}
\]
where $N$ is the source length. A uniform posterior has no influence. The denominator compensates for edges where few previous locations are possible. A prefix array gives all disjoint bin counts using two reads per interval. Use detached previous probabilities during training. Use $M=1$ at first turns, without a previous observation and in the two nonspatial controls. Reverse means replacing $P(j)$ by $P(N-1-j)$. Cleared means withholding the previous question as well as setting $M=1$. Use the same first-turn path in these three interventions.

## Training targets

Use normalized word spans, keeping the physical extent of the first through last token up to punctuation at their edges. Prefer source occurrences within the marked rationale when the answer repeats. Keep up to eight ties in reading order. When the response has no exact span or learned word, allow a contiguous quotation in the supplied training rationale at token F1 of at least one half. Rank by F1, then compactness and address. Give it half the ordinary loss weight. Do not manufacture a span for an unreachable answer. Minimize the negative log mass of all accepted actions plus 0.25 times the negative log mass the attention readout assigns to all marks of the training rationale, omitting a term when it lacks a target. Also retain Joint's 0.05 auxiliary language loss.

For image tests use the unaltered English printer and fixed Region release. Evaluate the additional earlier 100 pages with their own original archive when comparing to larger models. All real inputs and outputs must preserve their own physical identity. Where an image cannot be printed or a reading is over the limit or otherwise unavailable, use an empty record with reason, keep the turn and assign zero strict credit. Only training annotations enter the action inventory, alignments and auxiliary target. All fitted states, written strips and story-level files remain local.
