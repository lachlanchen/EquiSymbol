# Giving a language model a temporary visual vocabulary

[Question and comparisons](plan.md) · [Fixed tests](design.md) · [Training sources](training.json) · [Full comparison of inputs](training_check.json)

A picture can be a word even if it has no spelling. Number the distinct original rasters of a request in reading order. An image becomes an ordinary position in the causal sequence. Its input vector depends on the visible strokes. The number only locates the pixels for that request. Text and images share all sixteen layers of the language model.

## Learning to use a sign twice

At every image position in the question or page, compare the frozen drawing descriptor with earlier images by cosine. Give an earlier position \(j\) weight proportional to \(\exp[28(\cos(i,j)-0.38)]\) and include one null weight of 1. Padding and future images receive zero. Use this distribution to read five relative positions around each early match, with zero outside the earlier part of the image sequence. Each relative position has separate learned coefficients. A rank-48 projection of these five averages adds a residual to the later visual state after blocks 5, 9 and 13. A model can learn an association in either direction without being told where a row begins or what a letter means. No match weight reads a future neighbor.

The input adapter has a shared visual embedding and a rank-128 projection of the optical descriptor. The optical model and the language checkpoint are frozen. Both the visual and handle models get rank-eight updates for the combined query, key and value map and the output map of each attention block. This adds 409,600 parameters to the text comparator. The optical model and the additional parameters used only by the visual method count separately. The image ablation zeroes all stroke inputs and match residuals. It retains the positions, image flag, adapted weights and alias routes.

For hidden state \(h\), gate \(g=\sigma(w^Th+b)\), source occurrence keys \(K_j\) and \(q=Wh/\sqrt{96}\), the probabilities of text or end \(t\) and image \(r\) are

\[
 P(t)=(1-g)\operatorname{softmax}(Eh)_t,\qquad
 P(r)=g\sum_{j:\mathrm{picture}(j)=r}\operatorname{softmax}(Kq)_j .
\]

The text readout excludes private controls. Exact aliases share a probability and a returned raster. Use a single mode over both alternatives, with increasing index to break ties. Each returned image consumes one context position on the next step. Images generated earlier in the reply contribute through causal attention and do not create new source addresses.

For \(m\) source occurrences select the first \(m\) nonconstant normalized Walsh rows \(H\) at the next power of two strictly above \(m\). The public field is \(q^T(K^TH)\). Multiplication by \(H^T\) returns the original occurrence scores in exact arithmetic. During optimization the direct product avoids redundant transforms. For visual test generation apply the field before the image decision. Measure the score error and selected action agreement against direct computation on the same hidden states. The control handles use the model's ordinary tokenizer. All chosen output actions, including end, pass through the [balanced address code](../actions/README.md) before rendering.

## Reproducible comparison

The [material builder](../../../research/stream_mixed_material.py) uses the 25 Omniglot training alphabets and five development alphabets, disjoint historical **outlines**, and the assistant's retained SQuAD, CMRC and lexical training collections. Records distinguish identical and alternate drawings, one to three stage requests, whole and single-character substitutions, and picture retrieval or copying from English and Chinese lexical material. Stage names describe records in the source. A collection such as Liushutong need not be a distinct archaeological period.

The split hashes normalized outlines, so the modern labels of two different drawings can coincide. Among development charts, 533 of 545 distinct labels occur in the training charts (745 of 768 requests). The original [preflight](admission.json) preceded this correction to the split description. The [updated admission](admission-v2.json) also verifies the count before either fit. Historical test charts use only the displayed stages and forms as clues. Report label overlap separately.

The two versions contain 196,608 identical requests per epoch. They require 24,311,224 and 29,069,825 causal positions before padding. There are 252,614 image targets, including occurrences within ordinary sentences. The full check verified every expanded handle, prompt, target, training boundary and split. The base language model can already have seen the underlying words in development passages. This development set selects the adapter checkpoint only.

Use seed 744105 for initialization and add each epoch number for its order. Shuffle, sort within 8,192-row blocks by the longer representation, form batches of 64, then shuffle batches. Use the same row order and microbatches in both fits. A microbatch has at most 8,192 padded positions. Train with bfloat16 matrix products, FP32 master parameters, AdamW with moment coefficients 0.9 and 0.98, weight decay 0.01 and the [scheduled rate and clipping](design.md). Validate in FP32. Retain the mean of the four task losses as the selection statistic, weighting all replies equally within each task. A handle has multiple supervised tokens. Only the free comparison in original pixels has a shared unit across systems. Never report training loss in one alphabet as evidence it beats the other.
