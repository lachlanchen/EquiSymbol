# Training for a whole answer and retaining the original ink

Suppose the same name appears in the title and again in a caption. A user asking for names may want it once. Any of those two locations can support the answer. Under the [proposal model](learning.md) the probability of missing the name is the product of the probabilities of no proposals at either location. The same calculation works for a phrase appearing at arbitrarily many addresses.

Let $P$ contain all candidate addresses. A visual key $g$ represents one ordered sequence of glyphs. Denote the sum of the rates at its addresses by $r_g$. The probability of no proposal with this key is
\[
 \prod_{a\in P:g(a)=g}\exp(-\lambda_a)=\exp(-r_g).
\]
Different keys partition the **addresses**. Under the independent Poisson model their presence indicators are independent even when two candidate phrases share a word. The [Lean proof](../../../research/formal/SetReading.lean) takes the zero-event factors and the independent presence law as its starting assumptions.

## Two savings

The law on complete sets is normalized. Under exact agreement the optimal decision can include every phrase with $r_g>\log 2$ and omit the remainder. For example, two rates of 0.45 and 0.47 each give a presence probability below one half. Together the two places give a probability of about 0.60. A threshold at each address would miss the item. The largest rate within the phrase identifies the ink to show.

* **During training** the negative log probability of the exact set $Y$ is
\[
     \sum_{a\in P}\lambda_a -
        \sum_{g\in Y}\big[r_g+\log(1-\exp(-r_g))\big].
\]
The first sum is available from one scalar per view because the within-view weights are normalized. The second requires grouping only the annotated items. An empty set needs no exceptional label. Its cost is the first sum. The cost theorem requires positive rate at every requested item.
* **During reading** all copies of a phrase have the same length. If the total rate of an entire length column is at most $\log 2$, no phrase of that length can enter the displayed mode. This rule can skip most of the string comparisons even though the model computed each address score. The [code](../../../equisymbol/set_reading.py) uses a conservative margin on nonnegative binary64 sums over at most 4,096 rows. It evaluates close columns and drops a tie. This numerical implementation is checked separately from the real arithmetic proof.

The independence assumption has a cost. The rule can display mutually inconsistent items or quote nested spans. A decoder trained to maximize partial overlap can also prefer a different number of items. The [comparison](protocol.md) reports both outcomes on natural questions without reading the correct number of items.

The [kernel record](kernel.json) contains all 14 declarations. From the repository root, with Lean 4.12 and the local ILM Mathlib installation, run

~~~sh
python -m research.check_stream_theory SetReading
python -m pytest -q tests/test_set_reading.py
~~~

The numerical checks enumerate all address events on a pair of overlapping views, compare the loss with their total probability, check derivatives including low-rate cases, search every possible answer set on 80 small pages, compare the two length searches and exercise a repeated mark with no lexical label.
