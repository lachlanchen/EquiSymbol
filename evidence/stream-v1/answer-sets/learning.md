# A count learned from marks

[Protocol](protocol.md) · [Source inventory](roster.json)

Take the visual reader trained on [questions with and without answers](../reading-windows/). Keep all its optical, contextual and output weights at initialization. Fine-tune both copies of the same architecture independently on the same bilingual course. No new trainable coefficient is needed.

For one request let $v$ index a window and let $w_v$ be its fraction of owned start marks. Let $a_v$ be the learned evidence from the existing decision layer, and $s_{vj}$ the unnormalized score of legal address $j$ in that view. Define
\[
 R_v=w_v\log(1+\exp(a_v)), \qquad
 \lambda_{vj}=R_v\,\mathrm{softmax}_j(s_{vj}).
\]
The sum of rates is $\sum_v R_v$. Equal strengths imply the same total regardless of how the page was cut. A very long list can have a large rate. The mark limit still bounds the number of distinct phrases.

## One item, several places

The model posits independent counts at the addresses. Their Poisson means are the $\lambda_{vj}$. The displayed reply records presence, once per distinct visible phrase. For a collection of disjoint groups $G$, with requested groups $Y$, set $r_g=\sum_{j\in g}\lambda_j$. The probability that none of a group's addresses fire is $\exp(-r_g)$. Thus the complete negative log likelihood on one page is
\[
 \sum_v R_v - \sum_{g\in Y}r_g
   -\sum_{g\in Y}\log(1-\exp(-r_g)).
\]
This equality accounts for every unrequested phrase even when the program stores only the requested groups. Groups are disjoint as **sets of addresses**. There is no ban on intervals that share ink. During training Pooled takes every exact occurrence of a requested string in the original printed alphabet. First takes one group of size one at the earliest address per requested part. The latter loss asks all other addresses to stay silent. Empty targets cost just the rate sum. At inference both group the whole visible sequence by physical mark identity. No fuzzy equivalence, answer-frequency filter, tuning threshold or number of answers from the annotator enters the decision.

A presence-only decision uses $1-\exp(-r_g)>1/2$. Under the stipulated independence this gives the mode of the complete set. This is a property of the model. The correctness of one real answer can be strongly correlated with another. Score that limitation on the entire emitted list. Use double precision for the final likelihood and inference arithmetic. Use log-sum-exp when combining requested addresses in training and a limiting log approximation for extremely small positive rates. Recheck gradients and ties on small exhaustively enumerated examples.

## Training and replay

Compile the roster's 57,998 training requests in their recorded order. Keep all text, counts and training weights local. Use the frozen Joint phrase lexicon, glyph encoder and 960-site view size. Fit First and then Pooled with the original window batching algorithm, shuffling once per epoch with Python seeds 30261230 through 30261233. Use four complete epochs with at most 32 views per step. Initialize from the same Joint state, reset Torch's training seed to 30270109, use AdamW with the window schedule (peak 0.00002 for backbone and 0.0002 for the decision layer, 6% warmup followed by cosine decay to one tenth, gradient norm clipping at one). Minimize the sum of page losses plus 0.05 times auxiliary language cross entropy on each first window, divided by 16 each step. As in the initial reader the two scripts serve as training labels only. Use bfloat16 for eligible network kernels. Check finite gradients, all page visits, state signatures, restoration, time, board meter and peaks. Reset any preflight steps and keep only each final fit.

For evaluation print the same fonts as the earlier [page trial](../reading-windows/) with its original grayscale PNG and two-thirds downsample, resize and quality 60 JPEG. Print each question too. The network can see raw glyphs for text, while images use the earlier Region camera's observation of the visible marks. Suppress unsupported print only on the applicable input and count it as a miss. Retain the original pixel source of each returned item, the observed spelling and bounding regions. Do not use the projected answer spelling for the decision. Validate the emitted strings and glyphs against the observed sources. For an independent address score on pictures use original printed locations covered by the centres of the returned observed marks. Do not use them to improve the reading. Retain a separate report of the actual lettering trial including any missing transcription.

Training, release, image readback, tests and the manuscript will distinguish three claims. The new multiple-answer action can beat a single quotation with the same scores. The loss that pools mentions can beat a loss for single occurrences. The new reader can be useful for checking particular source documents. The first alone would not establish either of the other two.
