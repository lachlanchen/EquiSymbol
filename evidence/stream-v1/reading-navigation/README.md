# Which printed passage answers a question?

Given a question and several passages in Chinese, the reader chooses a run of up to 48 marks. It returns the marks at their original positions, a picture of the answer and a reusable glyph stream. The first public [application](../../../docs/ilm-client.md) accepts a single document and lays out overlapping views internally. This experiment supplies the full collection of candidate passages from each question's source documents.

## What changed

In a [previous comparison](../reading-scope/), changing the passage could make a further 76 targets available in 512 questions. Here the reader learns two decisions. It assigns each passage a probability and assigns every legal quotation within that passage a conditional probability. The product ranks an address. The most probable passage and the passage containing the strongest individual quotation differ on 147 of the 1,024 new questions.

For training, add the probabilities of **all** passages containing the answer. Within them add the joint probabilities of every exact occurrence. Minimize the negative logs of these two sums. If no passage contains the answer, train the first decision on the windows with highest subsequence recall, counting ties and using a quarter weight. Give these cases no endpoint label. One condition adds a quarter of the cosine distance to the hidden answer's mean visual direction. The comparison uses the same initialization and batches without this prediction term. At application time neither model gets the answer.

The [two fits](control.json) used identical visual projections, a fixed first six blocks of the [Transfer reader](../united-reading/) and five trainable contextual blocks. The [predictive reader](predict.json) has 81,538,662 parameters and 6,072,058 further stored coefficients. The fitted state includes 37,215,028 trainable parameters, 1,774,130 new. Two passes over 136,557 training questions, 28,637 with exact answer support, took 22,760 optimizer steps and about 864 seconds per condition on one RTX 4090 D. The whole board used about 259 kJ per fit. The [gradient check](derivatives.json) uses 48 actual training lessons. The [mathematical results](kernel.json) concern the loss and its derivatives.

## Exact answers

The [training and disclosure rules](protocol.md) were fixed before fitting. The three panels come from [DuReader 2](https://aclanthology.org/W18-2605/) development. The first two were used in previous comparisons. The new questions exclude earlier question identities, normalized questions and overlaps specified in the plan. Prior use by other models is possible. Score the first retained answer as primary. A capped response fails. These are exact pictured matches. A different valid wording earns no credit.

| Outcome | Earlier 571 | Additional 512 | New 1,024 | Restricted 714 |
|---|---:|---:|---:|---:|
| First answer in some window | 234 | 78 | 165 | 113 |
| In the original search result | 177 | 2 | 4 | 3 |
| In the predictive model's first passage | 80 | 27 | 65 | 50 |
| Transfer on original passage | 2 | 2 | 1 | 1 |
| First sentence of predicted passage | 35 | 14 | 26 | 22 |
| [Follow](../reading-on/) on original | 55 | 3 | 7 | 6 |
| Follow on predicted passage | 39 | 15 | 32 | 27 |
| Highest joint address | 56 | 19 | 46 | 39 |
| Same reader with a different question | 41 | 21 | 31 | 26 |
| Highest joint address without prediction loss | 56 | 19 | 48 | 39 |

The restricted column uses only new questions without candidate-window overlap with the earlier Follow training inputs, checked by entire windows and aligned 32-mark runs. The new set has 28,768 candidate windows. Of 531 search questions only 48 had a first answer anywhere in the windows and 14 were quoted correctly. For the 493 community questions the counts were 117 and 32. Allowing any retained reference raises overall availability to 263 and quotation matches to 60.

Question-paired 95% intervals use 10,000 resamples. On the new panel the quotation gained 4.39 percentage points over Transfer (3.13 to 5.66). Changing the question cost 15 net answers, with 25 gains for the actual question and ten losses. The paired advantage was 1.46 points (0.39 to 2.64). These gains support an optional quotation tool. The model still missed 978 first answers. It always chooses a location when a usable passage is present. It has no verified test for whether the passage answers the question.

**The additional prediction loss did not establish a benefit.** The two extra hits of the matched control are within uncertainty. Follow gained over its original search on the new panel but missed its joint comparison with the lead sentence. On the earlier panel the new search lost 97 supported passages and 16 Follow answers. Earlier selection favoured coverage under the original search. Keep the old interface defaults and inspect the highlighted source.

## Verification

[Source reservation](reserve.json) · [Training lessons](lessons.json) · [Preflight](preflight.json) and [corrections](packing.md) · [Scores before answer generation](pickup.json) · [First output and replay](write.json) · [Accounting for two failed summaries](replay.md) · [Physical reconstruction](seal.json) · [Results](result.json) · [Independent code path](recount.json)

The recheck found no shared question or window under the new passage-selection training screen, verified 55,029 original windows and read 347,945 marks in 11,529 distinct displays. The three writer passes matched every discrete decision. The first supplies all 23,177 outcomes and the third supplies cost. The first two did not save energy measurements. The recheck reproduced all 456 intervals to within $1.4\times10^{-16}$. Model coefficients and benchmark language stay in the local research installation.
