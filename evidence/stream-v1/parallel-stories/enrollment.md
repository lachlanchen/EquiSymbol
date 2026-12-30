# Two plot accounts of the same film

We reserved 106 questions on **55 films** before running the story application. Each question receives the original plot, a different telling of the same film and a displaced plot. We keep all 318 requests. No DuoRC training example was used to train the story adapter.

|Selection step|Count|
|---|---:|
|Movie identifiers shared by the two development releases|160|
|Over the visual page budget on at least one side|103|
|Films within both page budgets|57|
|Questions shared by wording within film|581|
|Missing an answer on at least one side|117|
|Eligible before the local training screen|464 questions on 56 films|
|Films excluded by long strings shared with local sources|1|
|Question occurrences excluded by an earlier question bank|8|
|Question already chosen on another film|1|
|Eligible occurrences beyond the two-question limit|344|
|Enrolled|106 questions on 55 films|

The [source screen](reserve.json) compared both plots with 244,454 distinct passage sources in the local reading study, 6,540 CoQA, 2,290 story adaptation and 689 earlier evaluation sources. One film had a long match in the reading study. The question filters also use the earlier question banks. These checks do not establish the contents of pretraining.

The browser drew 215 of the 216 distinct pictures. One SelfRC plot failed to render and affects two first-version requests. Both stay in the denominator with zero credit. All question pictures, second-version plots and displaced plots were available.

[Protocol](protocol.md) · [Selection](../../../research/parallel_stories/reserve.py) · [DuoRC study](https://aclanthology.org/P18-1156/) · [Upstream release](https://github.com/duorc/duorc/tree/f8520942ea5e98e135e1eae0f6851db86d3407d9)
