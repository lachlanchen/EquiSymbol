# Which parts of a page should enter visual language memory?

[Whole images](../optimal-view/) · [Several readings](../open-sheet/protocol.md) · [Backbone](../reading-field/source.json) · [Selection of documents](../reading-field/material.md)

At 2,560 spatial positions the reader got 2,227 of 2,801 infographic questions exactly right. At 1,280 it got 2,098. A question-dependent magnifying glass cost more and got fewer answers right than the latter. Here we ask whether we can keep fine detail throughout a large page and reduce its cost inside the language model. The reader must be able to open the page before receiving a question.

The proposal is to **predict the change in attention output from leaving out parts of the image**. During learning we can show an intact document and a real question to the reader. The student sees only the vision encoder's page representations. It predicts two measures on the page, from which we choose a fixed number of sites to retain before running any language layer. The full page, the glyphs and their coordinates remain available at the interface.

Visual token reduction and attention prediction have substantial precedents, including [VisionZip](https://arxiv.org/abs/2412.04467), [MAP](https://arxiv.org/abs/2608.06411), [CAPA](https://arxiv.org/abs/2602.00247), [CAPruner](https://arxiv.org/abs/2611.00058) and [ResPrune](https://arxiv.org/abs/2603.21105). [ValueDiff](https://arxiv.org/abs/2609.23314) uses distance from a value mean in cache eviction. We test a particular distillation target and a decision on **one reusable state for the entire page**. We make no claim to be first to use values, predict attention, or compress a picture. [Spatial audits](https://arxiv.org/abs/2608.00077) and [pixel interventions](https://arxiv.org/abs/2612.08141) explain why a surviving site does not prove a word was read locally.

## A fixed-query teacher

Use the original unmodified 8B reader. At the final position of the original prompt, recover the attention at every head of every language layer. Give equal weight to all 1,152 heads. For one such head let $a_i$ be its full attention distribution over all causal positions, $v_i$ the values and $y=\sum_i a_i v_i$. Put $s^2=\sum_i a_i \|v_i-y\|_2^2$. A constant head contributes zero normalised change. Define the two nonnegative measures on the image by
$$
 m_i = \mathbb{E}[a_i],\qquad b_i = \mathbb{E}[a_i\|v_i-y\|_2/s].
$$
The expectation first averages over heads. Over different questions it may also average conditional on the page. The learned quantities are estimates. Each measure has sum at most one by normalisation or Cauchy–Schwarz. Leave the remainder in a separate bin.

With the other quantities fixed within each head, deleting the sites $D$ gives $y'$ and
$$
 (1-a(D))(y'-y)=\sum_{i\in D}a_i(y-v_i).
$$
Thus the mean of $\|y'-y\|/s$, weighted by the attention mass that survives within each head, is at most
$$
 R(D) = b(D)/(1-m(D)).
$$
This is a bound for a local intervention with frozen queries, keys and values. It makes no prediction about exact logits after reprocessing a whole sequence. Real answers test that extrapolation.

To minimise the ratio at fixed size, find the smallest scores $b_i+\lambda m_i$ and use those sites as $D$. The right $\lambda$ equals the optimal ratio. Use [fractional optimisation](https://personal.utdallas.edu/~chandra/documents/lp/frctnl.pdf), checking the final ranking and the residual of the scalar equation. Resolve equal scores in favour of retaining earlier sites in raster order. Work out a bound accounting for prediction error and stopping tolerance before interpreting the results.

## Learning

Reuse the original [4,096 DocVQA pages](../reading-field/material.json) with one actual training question per page. These were selected for earlier work using the availability of an unambiguous aligned answer. This experiment uses neither the answer words nor the boxes as fitting targets. Use a new document-level hash split fixed before observing the teacher. Use 1,536 pages to learn, and 512 from other documents to check the local intervention, including overlap with the earlier word boxes. Reject repeated images across the split. Do not use the 512 to select a checkpoint, budget or method. These pages are from the official training partition.

Fit a single small network with two outputs by the mean of the two categorical cross-entropies. Keep the supervised question, the attention observation and all text states out of its input. Use all high-resolution page sites in the vision transformer and retain up to **768** sites in the language model. Keep absolute rotary coordinates, surrounding content, relative order, visual residuals at their corresponding positions and the same answer policy. A reduced sequence may change the context of every retained site. Verify the all-retained path on real pages and compare the teacher and fractional solver with independent calculations. Freeze the precise learning and implementation choices separately before training.

## Comparisons on human questions

Use the same 500 [InfographicVQA](https://site.docvqa.org/datasets/infographicvqa) validation pages and 2,801 questions. These results will be on previously measured data. No fitting, budget tuning or threshold selection on these pages. Use one shared, question-free state for each method on each page. Retain every prediction and failure.

* **Response** keeps the sites chosen by the predicted ratio.
* **Mass** keeps the largest predicted attention masses in the same fitted model.
* **Contrast** keeps sites with the strongest local printed detail, measured in the actual image plane.
* **Grid** spreads the same number of choices uniformly across the page.
* **Small** resizes the complete page to at most 768 sites before encoding.
* **Full** uses the [high-resolution reusable state](../open-sheet/protocol.md) from the complete 2,560-site image. Also test the intermediate 1,280-site reusable state on every page. Keep the original independent high and intermediate controls as separate historical comparisons.

Verify complete prompt positions and exact visual output packets for the new conditions, including feedback and natural stops, before joining to any benchmark answers. Follow the earlier 64-decision limit, normalisation, exact match and ANLS rule. Repeat the first and last questions on the first 16 pages in reverse order for the principal condition. Include pages with one question. On the first 64 pages in the earlier order, include a fresh high-resolution reusable comparison and all other conditions, rotating order across pages. Count all page preparation after the common image opening and optical step, all selection and transfer, every independent question, and glyph generation. Include program startup, common costs, fitted-state bytes, prefix cache sizes, peak allocated GPU memory and whole-board energy separately. Report the costs of obtaining the teacher signals, fitting and evaluation. Do not equate the retained fraction with a speedup.

Use 10,000 paired percentile draws of whole pages with PCG64 seed 1200426. For accuracy use the change in total credit divided by total questions. For speed take the ratio of summed times on the matched sample. Report two-sided marginal 95% intervals and both directions of answer changes. For evidence that predicting the response matters require positive lower ANLS limits against Mass, Grid and Contrast. For an efficiency recommendation require positive lower ANLS limits against Small and 1,280, a lower limit above −0.01 against Full, a lower speed ratio above one against both 1,280 and Full, and identical reissued paths. Report failures separately. No automatic replacement of the existing reader.

One RTX 4090 D, 94% CUDA allocator ceiling, one host core, 20 GiB RAM for GPU jobs or 8 GiB for CPU jobs, zero swap. Run one heavy job at a time. Each GPU phase is limited to eight hours, each CPU phase to two hours. Use bounded, restartable partitions if needed. Keep source images, question wording, per-question replies and training activations private. Release aggregate results, learned weights, methods, theory and costs.
