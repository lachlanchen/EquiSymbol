# Why a teacher can change the odds of stopping

[Population calculation](result.json) · [Design](protocol.md) · [Counterexample and alternative score](geometry.md) · [What ten votes imply](ten.md) · [Neural experiment](../ink-prediction/)

On all 5,000 photographic questions, grouping the real paths changed the best probability distribution at 6,751 of 7,381 histories with competing continuations. Yet none of 36,450 strict comparisons reversed across the three groupings. At 81 of 810 histories with tied leaders, the real paths separated some of the leaders. The mismatch costs about 0.00029 bits per complete answer on average. This result concerns the loss at the observed response frequencies. It cannot explain the neural reader’s 2.40-point gain over the original reader on its own.

The calculation asks what a learner would prefer if it could optimise one separate prediction at every observed history. The teacher knows the exact frequency of the ten human responses and supplies its conditional predictions. This is a mathematical control. It cannot answer a new question.

## From ten responses to a tree

We used 5,000 [TextVQA](https://arxiv.org/abs/1904.08920) questions on 3,166 photographs and omitted 0 questions for unrepresentable responses. We preserved spelling, spaces and repeated responses in all ten annotations. Every path ends with the action to stop. Of the 201,417 visits, some share exactly the same question and preceding actions. This yields 7,381 histories with competing continuations and 42,921 with a single successor. A deterministic history has no competing action in this calculation.

The auxiliary similarity compares square roots after grouping. Real paths uses the first one, two and four visual events and the full action. Shuffled uses a fixed permutation of the visible paths at all resolutions. Complete only compares individual actions at every resolution. The ordinary likelihood term remains identical across conditions.

Grouping | Moved | Ties | Split | Lost | Mean TV | Max TV | Excess
---|---:|---:|---:|---:|---:|---:|---:
Real paths | 6751 | 810 | 81 | 0 | 0.6313 | 1.3689 | 0.28853
Shuffled | 6732 | 810 | 45 | 0 | 0.6645 | 1.3689 | 0.31270
Complete only | 6723 | 810 | 0 | 0 | 0.6767 | 1.3689 | 0.32286

Moved counts histories at which the total variation distance (TV) from the frequency distribution exceeds 0.00000001. Ties counts histories with multiple leading actions before fitting. Split means some but not all of those leaders cease to be best. Lost counts histories on which none remains best. TV is in percentage points, with the mean weighting branching histories by visits. Excess gives the extra expected log loss in thousandths of a bit per complete answer.

## Does the grouping matter?

Difference | Excess | Lower 95% | Upper 95% | Positive | Negative
---|---:|---:|---:|---:|---:
Real minus shuffled | -0.024169 | -0.026268 | -0.022121 | 485 | 1315
Real minus complete | -0.034336 | -0.036457 | -0.032271 | 96 | 1443

Differences have the same units as Excess. Intervals use 10,000 paired bootstrap draws of photographs. The last columns count individual questions with differences larger than 10⁻¹⁴ bits in absolute value in each direction. Histories and photographs belong to this finite panel.

## Numerical and formal checks

Across 22,143 optimisations we checked 36,450 strictly ordered pairs by their integer vote counts. We converted the numerical solutions to fractions, normalised them, and enclosed the square roots on a grid of spacing 2⁻⁸⁰. The bound on the distance to a stationary solution leaves 0 potentially ambiguous comparisons at the stated tie threshold. Lean checks the [power score](proof.json), [ten-vote ordering](ten-proof.json) and [distance bound](stationary.json). These proofs do not certify pretraining, calibration of the actual teacher, or the implementation.

The alternative power score is linear in the teacher's target mass. Its optimum under the stated assumption is the empirical law. The largest numerical gradient residual at that law was 2.55e-15. What a shared neural reader does with the alternative objective is a [separate training question](../visual-lessons/).
