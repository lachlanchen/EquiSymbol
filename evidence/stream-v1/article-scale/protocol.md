# Learning one scale for each field of view

[Earlier long paragraphs](../overlap-reading/) · [Reader](../visual-phrases/) · [Visual features](../visual-support/method.md) · [Question corpus](../reading-transfer/corpus.md)

The earlier reader located 174 of 256 answers on long glyph streams by comparing overlaps, against 160 within the opening window and 171 by averaging raw weights. It could not reliably distinguish the two ways of reading the whole text. The offline reader found the article *water* and stopped at 1,513 marks. We want it to read a new article in full without losing access to its marks.

A within-window log loss cannot determine an additive constant for that window. An arbitrary shift leaves every local prediction intact and can reverse a comparison of two distant regions. [Clark and Gardner](https://aclanthology.org/P18-1078/) learned a shared normalization for reading multiple paragraphs. Here one frozen image model supplies all the local predictions. We learn a **single linear function of the visible evidence** to place them on a common scale. A physical answer may belong to two windows. Its representation and its training weight should not double because of a page cut.

## Registration

Register before opening the new development archive or counting eligible requests. Use [NewsQA](https://arxiv.org/abs/1611.09830) from the [MRQA 2019 release](https://github.com/mrqa/MRQA-Shared-Task-2019). The SHA-256 of the existing original training archive is `f1ccbf2d259ce1094aacde21a53592894248e5778814205dac94f0b086dbe968`. The [development archive](https://s3.us-east-2.amazonaws.com/mrqa/release/v2/dev/NewsQA.jsonl.gz) matches the published MD5. Its SHA-256 is `66bfb10cab2029bbc7d1afaece20c35fac341b1c179d15b70fde22a207f096ae`. Do not change the existing trained reader or the previous comparisons. This study has one source domain. The earlier long forum posts and news paragraphs become a fixed transfer panel only.

Use whole contexts of 961–4,096 characters and queries of 1–256. Replace each whitespace character by a space without moving any position. Keep exact detected answer annotations which occur among the supplied strings and fit in 96 positions. Accept all occurrences of these answers. Require a legal printed representation in both of the previous typefaces. For training take every such NewsQA question retained by the original 335,002-question course, restoring the **full** context at its original address. No crop selected from the answer enters the reader. Do not fit to a new answer on any earlier evaluation page.

For development screen normalized questions and 47-character shared runs against earlier reading material, full NewsQA training contexts and earlier long pages. Screen a preliminary set of at most 320 documents against the original 9,258,002-record training stream. In ascending SHA-256 order of the complete horizontal context, take the first two eligible questions with distinct prompt strings and disjoint answer positions in published order. Avoid repeated contexts and questions across selected articles. Keep the first 256 surviving documents or all if fewer. Require at least 128 distinct documents, 32 questions beyond the first window and 5,000 training questions for a decision. Count all exclusions. The initialized multilingual network and other sources of prior text can have additional exposure. Keep the texts, references and outputs private. Freeze original addresses, question hashes and both image inputs before generating replies. Cover all conditions and all failure cases before scoring.

## The learned variable

Use Bound on exactly the previous partition of 192-mark overlaps. For each interval $i$ in window $w$ let $m_i$ be its total number of observations across windows, and define

$$
p_w(i)=\frac{\exp(s_{wi})/m_i}{\sum_j\exp(s_{wj})/m_j}.
$$

The 2,310 components of $x_w$ are the existing [support features](../../../equisymbol/visual_support.py) of the ordinary local distribution before this correction. They include the averaged question, winning and expected answer representations, their comparisons, optical and positional effects through the frozen reader, and six score and length statistics. No absolute page position, answer location, reference or passage name is provided. Subtracting a per-document mean is free because a common offset cancels. Scale the six scalar features by their training standard deviations floored at 0.01, keep the six normalized vectors unchanged. Learn one vector $v$. Base weights count legal events once, $a_w=\sum_{i\in w}1/m_i$. The global distribution is

$$
g_w=\operatorname{softmax}_w(\log a_w+v^\top x_w),\qquad
p(i)=\sum_{w\ni i}g_wp_w(i).
$$

Use the complete distribution, earlier starts then shorter spans for ties. When every local score is constant and $v=0$ this base measure is uniform over distinct intervals. An additive shift of any one window's scores disappears. The original short model runs unchanged whenever the whole request fits one window.

For a training question with a nonempty set $A$ of valid physical answers, the desired mass on window $w$ is $t_w=\sum_{i\in A\cap w}1/(m_i|A|)$. Fit by mean cross-entropy of $t$ against $g$ plus $0.005\|v\|_2^2$. This is a strictly convex upper-bound objective for the cost of the answer set, up to constants independent of $v$. Use full-data double-precision L-BFGS from zero, at most 200 iterations, gradient tolerance $10^{-7}$, record the actual finite gradient. Require maximum absolute gradient below $10^{-4}$. The sole fixed control on this feature set is $v=0$. No checkpoint selection, adaptation or search on the development panel. Verify the probabilities, feature gradients and repeated-interval accounting first.

## Comparison and decision

Use the [same six-block model](../visual-phrases/release.json), question erasure and geometry scoring as the [long reader](../overlap-reading/protocol.md). Compare the learned distribution with its zero control, First, Raw, Local and Overlap on the same frozen windows. Save exact physical locations, named spellings, both questions right and late hits separately. Require all output records including actual reply glyphs, failure or stop. Rederive the mode and normalization independently. Contrast individual locations in 10,000 paired resamples of documents (PCG64 617301 through 617303 for glyphs, sans and serif). Report 2.5 and 97.5 percentiles.

For use on long articles require a positive lower limit over First and over erased questions on every format, a positive lower limit over the zero control on glyphs, and a lower limit of at least −3 percentage points against **both** Raw and Overlap on every format. Require no more than three points lost in each format on the pooled earlier 128 paragraphs compared with Overlap. Declare an improvement over Overlap only if the new lower limits against it are positive in every format. Retain the default limit on any failed use criterion. Document costs for the whole reader with and without the additional weights. This is evidence about extraction. Never present a retrieved fragment as a verified etymology.

Run one heavy stage at a time. Limit each preprocessing, fitting or scoring job to one CPU core, 8 GiB with no swap and 90 minutes. Each GPU feature collection or evaluation may use one RTX 4090 D, one host core, 20 GiB each of host and allocated device memory, no swap and 90 minutes. Do not publish the article texts or model answers.
