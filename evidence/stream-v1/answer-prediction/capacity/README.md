# Why changing the answer prediction alone cannot fix the reader

[Three readers](../) · [Method](protocol.md) · [Proof](https://github.com/lachlanchen/ImagizedLanguageModel/blob/e1b7c377/references/answer_direction.md) · [Measured counts](result.json)

The compact reader predicts what the beginning and end of the right answer look like. If its two predictions were perfect, could it recover every answer?

We held the visual keys and the rest of the scoring function fixed. First we gave the predictor the actual keys of the accepted endpoints. This recovered another 253 answers. It also lost six that the fitted reader had selected, because a direction different from the accepted key can distinguish it from a close rival more effectively. A second test allowed **any** two directions of norm at most one. In 500 questions a higher base score, or a collection of competing intervals, ruled out every acceptable answer.

| Question set | Fitted successes | Added by true keys | Other numerical wins | Excluded | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: |
| English MLQA | 194 | 39 | 131 | 134 | 0 |
| Chinese MLQA | 66 | 109 | 210 | 316 | 4 |
| DRCD development | 323 | 105 | 128 | 50 | 0 |
| All questions | 583 | 253 | 469 | 500 | 4 |

The columns assign each question to the first applicable category. Giving the accepted keys unconditionally won 230, 175 and 425 times, including questions already answered correctly. Numerical wins use a search with access to the accepted locations. Both interventions are diagnostic. The fitted reader retains its [original scores](../result.json).

For 413 of the 500 exclusions, each accepted interval had a single decisive rival. The remaining 87 required a mixture for at least one interval in the certificates we found. For each certificate, scale the stored binary32 coefficients by $2^{149}$ and multiply the rival weights by their common denominator. Let $d$ be the integer base lead of those rivals and $a,b$ the squared norms of their two weighted key differences. We required $d>0$, $s=d^2-16(a+b)>0$ and $s^2>1024ab$. This tests $d>4(\sqrt a+\sqrt b)$ without rounding.

The statement concerns real arithmetic on the recorded coefficients. The replay covered 56,584,064 legal intervals. The largest discrepancy between a reconstructed score change and the original floating-point change was $3.15\times10^{-6}$, and the largest computed prediction norm was 1.000000108. This test does not put a ceiling on a reader trained to change the base terms or the keys themselves. Those terms matter especially on Chinese MLQA, where 316 of 705 questions were excluded.

[Source](../../../../research/answer_prediction/capacity.py) · [Training question-dependent scores](../../reading-transfer/training.md)
