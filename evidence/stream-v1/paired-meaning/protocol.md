# Predicting another reading of the same sentence

[Evaluation on WMT21](news.md) · [Shared reader and writer](../tied-writing/) · [Corpus construction](../../../research/stream_parallel.py) · [Answer actions](../page-encoder/writing/actions.md)

A writer can predict the next letter from its own earlier strokes while giving little weight to the picture it should translate. The [smaller recurrent writer](../folded-writing/) scored 0.1254 on screened news where the larger writer scored 0.2729. Protecting the end event alone left a large gap. A [separate page experiment](../page-first/) also found that predicting the common part of two readings failed to recover accurate locations. Here the training target is the other language's complete visual response. Test whether its content and the contrast between earlier and later marks can be anticipated **before the first stroke**.

[Visual translation](https://arxiv.org/abs/2104.08211) investigated images in place of a discrete source vocabulary. [Multilingual contrastive translation](https://aclanthology.org/2021.acl-long.21/) and [word alignment](https://aclanthology.org/2022.findings-naacl.134/) use parallel data to shape the encoder. [I-JEPA](https://arxiv.org/abs/2301.08243) predicts hidden regions in representation space. [BERT-JEPA](https://arxiv.org/abs/2601.00366) studies multilingual sentence representations. A [recent analysis](https://arxiv.org/abs/2607.23531) raises a concern about predicting a single mean when several quite different wordings would make sense. We study a narrower question. Is there useful **ordering information** in an answer that a visual encoder can predict, beyond recognizing its overall content? The system still has to draw or lift the answer in full. The comparison uses supervised parallel data and a frozen visual teacher. It cannot establish a benefit for self-supervision.

## One corpus and one starting writer

Use the complete final Tied state, independently of its comparison with earlier writers. The course uses only the original training addresses. Include every eligible parallel request once. The frozen training ledger contains 1,521,735 pairs in News Commentary, TED and OPUS, each used in both directions. These are corpus pairs of varying quality. Never use the development split, outside model replies or a new translation for training. Randomly retain one in eight of the other eligible requests, including pictured examples, by taking a fixed stride in an independent shuffle within each collection. These rehearsal requests get the previous loss alone.

Group parallel addresses by collection, target language, source width, action width and a separate target-picture width budget. Verify the language using both the original directed archive and physical prompt/answer boundaries. Reject a missing or incompatible partner. Pack two halves per update and account for duplicate padding with zero loss. Keep the same order, augmentations, two presentations per pair, source widths, writing actions, optimizer and decisions for each continuation. The old writer's training-only instructor Shared stays frozen. It never receives a test reference.

## What the target means

Represent each completed translation as a visual input to Shared between the original structural markers for a user message. Use the actual glyph pictures from its training archive in the canonical print. No code label is a feature. The writer sees only the original request. Its training predictor reads the visible positions in the bidirectional page before any decoder step. On both sides exclude controls and padding. Let $z_i$ be the contextual state at visible position $i$, indexed from zero among $m$ marks. Define

$$
g=\sum_i z_i/m,\qquad
h=\sum_i a_i z_i/m,\qquad a_i=\operatorname{clip}(m-2i-1,-1,1).
$$

The middle mark in odd lengths contributes to $g$ only. The two components are the common and signed parts of two half averages with the middle cell shared equally. Exchanging these two averages changes $h$ to $-h$ and preserves $g$. This is an operation on contextual states. It need not equal encoding a string backwards. A 512-wide predictor takes the two summaries of the question and produces $p_i,q_i$ for request $i$. Center the teacher's two components independently across the real requests in the current half. Normalize each target component and each predicted component separately, using a norm floor of $10^{-6}$. A zero component stays zero.

Use the other translations in the same half as alternatives. For a predicted pair and a target pair let

$$
s_{ij}^{\pm}= 10\,p_i^\top g_j \ \pm\ 5\,q_i^\top h_j .
$$

The auxiliary loss is cross entropy among these $2B$ scores, with label $(i,+)$ in a half of $B$ real requests. The normalizer includes every term, including equal scores. Subtracting a common content bias from the logits does not change the answer. An irreducible one-bit uncertainty about the sign remains whenever the second term is zero. Restrict this objective to halves with at least four real parallel requests. Compute the directed retrieval hit rate and same-translation sign margin before updating the weights. These internal statistics describe the supplied alternatives only.

* **Practice** trains the same full writer on the hard decisions and teacher signals of Tied. The auxiliary predictor sees detached states. It has no effect on any writer gradient.
* **Mean** sends the auxiliary gradient to the writer but uses the common component only. Both signs receive the same score. The repeated alternatives add the same constant to each loss.
* **Order** sends the full auxiliary gradient to the writer.

The training-only predictor is layer normalization, a dense map from 512 to 512, GELU and a dense map to 512. No predictor, alternatives or reference pictures are exported. At inference a request still takes exactly one page reading followed by causal drawing, lifting and control decisions. No dictionary, retrieval or translation head supplies an answer.

## Fixed learning rule

Set the random seed to 603520. Use float32 master weights, bfloat16 automatic mixed precision on one RTX 4090 D and the original action supervision, including its sampling and distortion policy. Accumulate the two halves divided by the common number of active decisions. Within each half add 0.04 times its mean auxiliary loss multiplied by its active decision count. Use a separate global gradient norm cap of one for the predictor so its detached training cannot change the writer's clipping. Use the Tied AdamW grouping, moments and decay. Peaks are 0.00012 on reading-specific parameters, 0.000032 on common and causal weights, 0.000016 on the pen and 0.0006 on the predictor. Warm up for 3% of the updates and then decay by the same cosine to 8% of peak. Each continuation starts a new optimizer. Keep final weights only for comparison. Restore a checkpoint solely to finish an interrupted trajectory with the same code and state.

Before the three fits, verify the source and answer projections against the original private archive. Bind the WMT21 exclusions, original Tied comparison and terminal weight digest. For each path train and discard the registered stress cases and at least 64 evenly spaced batches on original training data. Verify shared initialization, nonzero writer gradients, an unchanged teacher and the isolation of the practice predictor. Check that sign reversal exchanges columns and preserves the content term. Use Order to estimate full duration from the timed subset, using an equal-step extrapolation. Require less than 100 minutes per fit by that estimate. If it misses, keep the preparation and revisit cost before another comparison. Allow up to 120 minutes per arm, 19 GiB peak device allocation and 20 GiB host memory. Preflight can take up to 30 minutes. All GPU runs use one CPU and one board. All offline work uses one CPU, no more than 8 GiB and no swap. Allow at most 90 minutes per collection or evaluation stage. Keep texts, weights and individual predictions local.

## Decision

Keep the five sets of answers separate. Compare the Tied parent, Practice, Mean, Order and the larger Shared model. Apply the [registered WMT21 rule](news.md) to Order versus Practice and Order versus Mean. A gain specific to signed order requires **both** comparisons, including the lower limits, directional and ending safeguards. Apply the same checks to Mean versus Practice as a secondary content test. Neither an auxiliary hit nor a gain on held news alone changes the user-facing writer.

For a candidate for deployment also require a positive WMT21 macro lower limit against Tied with no direction losing, retention of all 14 original task rates within two points of both Tied and Shared and the original spelling and question-sensitivity tests for free reading relative to Tied. Check the earlier translation sets using the earlier retention and ending thresholds of [Tied](../tied-writing/protocol.md), including preservation against Shared. Use new predictions on WMT21 for all five and reuse prior answers on earlier tests only for an identical frozen model and interface. Jointly close all predictions on each new test before grading it. Report separate decisions, all misses, and any unavailable scores. A new default requires its own production replay. One training trajectory per method supports paired evidence over evaluation articles, with no estimate of variation across seeds.
