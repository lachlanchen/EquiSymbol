# Customer questions on unseen review tasks

The review influenced which words came back. The reader was weak at judging whether they answered the question. With pictures of both the question and the review, the passage specialist scored 38.98 out of 100, the best of the three readers. Always declining earns 50 on the same balanced measure.

A product review might mention the right object without saying what the customer wants to know. We used all 1,487 development examples in [SubjQA](https://aclanthology.org/2020.emnlp-main.442/). A review with no nonblank answer span calls for a decline under this convention. Of the 1,487 examples, 647 have an answer and 840 call for a decline. The readers were frozen before scoring. None had a SubjQA training pass here. Wording can recur in previous training corpora.

## Two pictures per request

We printed each published question and review in the same typeface as the [earlier transfer test](../shared-turns/). The typed view uses the same visual input layer. The other-review view keeps the printed question and exchanges the review within its category. It tests dependence on the page. A replacement may still contain an answer. The images are controlled renderings of human writing.

Reader|Input|Balanced|Word F1 if answerable|Right decline %|Exact|Overall F1|Usable %
---|---|---:|---:|---:|---:|---:|---:
Joint|Two pictures|38.98|26.18|51.79|33.96|40.65|95.16
Joint|Typed|38.89|26.00|51.79|33.89|40.57|94.96
Joint|Other review|31.94|3.29|60.60|34.23|35.66|94.69
Start|Two pictures|34.38|19.72|49.05|29.46|36.29|95.16
Start|Typed|34.26|19.58|48.93|29.39|36.16|94.96
Start|Other review|29.92|1.15|58.69|33.15|33.65|94.75
Places|Two pictures|34.98|19.13|50.83|30.33|37.04|95.16
Places|Typed|34.66|18.84|50.48|30.06|36.71|94.96
Places|Other review|31.29|1.02|61.55|34.77|35.21|94.75

The primary score weights answerable word F1 and accuracy on declines equally, on a scale from 0 to 100. Always declining gives 50 balanced points and 56.49 overall exact. Joint is the [passage specialist](../shared-turns/). Start and Places are the [two students](../reading-together/) trained on the same examples, with Places also learning the teachers' probabilities of quoting each location. The files use the labels `warm` and `full`, respectively.

The best answerable F1 for Places came in the travel reviews, at 26.70. Here it also made the fewest correct declines in proportion to their number. The two components measure different skills. An irrelevant quotation can match a few words by chance. A decline receives full credit only on questions with no annotated answer.

## Errors by collection

Collection|Titles|Answerable|Decline|Joint|Start|Places|Places F1 if answerable|Right decline %
---|---:|---:|---:|---:|---:|---:|---:|---:
Books|132|90|166|35.14|32.70|30.90|17.23|44.58
Electronics|151|98|157|43.14|36.27|36.47|16.25|56.69
Grocery|101|98|120|37.58|34.61|35.46|15.93|55.00
Movies|171|96|165|33.92|32.27|34.74|15.53|53.94
Restaurants|120|123|144|42.09|35.64|37.14|19.43|54.86
TripAdvisor|78|142|88|38.53|31.05|30.40|26.70|34.09

Each reader's single column gives the balanced score on the two pictures. Places omitted 182 available answers by declining, answered 362 questions without a span, and returned 427 correct declines. Failures (72) and unreadable replies (0) count against the reader. The printer missed 0 reviews and 0 questions. We kept every case.

## Differences and uncertainty

Comparison for Places on pictures|Difference in points [95% interval]
---|---:
Balanced vs Joint|-4.00 [-5.96, -2.06]
Balanced vs Start|0.60 [-0.44, 1.66]
Balanced vs always declining|-15.02 [-17.08, -12.98]
Answerable F1 vs the other review|18.10 [15.76, 20.53]
Balanced vs typing in both fields|0.32 [-0.24, 0.91]

Intervals resample whole title groups within each domain, for 10,000 draws, keeping all model and input comparisons paired. 753 groups contributed. The typed comparison was descriptive.

Places gained 18.10 answerable F1 points from the correct review relative to the displaced page. Its disadvantage against Joint was 4.00 balanced points, while its difference from Start was inconclusive. Supplying text directly gave a similar result to supplying two pictures. The transfer criterion failed. These readers cannot be relied on to decide what a particular customer actually reported.

[Protocol](protocol.md) · [Sources](sources.json) · [Original calls](seal.json) · [Aggregate scores](result.json) · [Reproduction](../../../research/customer_questions/). Original words, titles, images and individual replies remain private.
