# Which information should survive compression?

[Experiment](protocol.md) · [Selection](selection.json) · [Training loss](../../../research/parallel_reading/loss.py) · [Lean source](../../../research/formal/ParallelReading.lean) · [Kernel check](proof.json)

The 4,096 training problems each support two requests. Both may ask for the same number or fact. One asks for the short answer, the other for a computation or the entire option. On all 2,048 science questions the first disagreement was a decision to stop. On 2,014 of the 2,048 maths questions both answers had to continue with different symbols. A stop detector alone cannot address this second failure.

The paired loss asks a reader to preserve the distinction between two requests under a change in appearance. At the first different position the correct earlier output is identical in the four views. Give the intended next action probabilities $a,b,c,d$ for the short request typed and pictured, then the extended request typed and pictured. Include ordinary and closing actions. For positive probabilities let

$$L=\log\frac{1/a+1/b+1/c+1/d}{4}.$$

Training evaluates the expression by subtracting $\log 4$ from the log-sum-exp of the four cross entropies. The derivative with respect to one cross entropy is its reciprocal probability divided by the sum of all four reciprocals. A low probability increases its weight without increasing the total weight. Ordinary answer loss still applies throughout the answer.

## Three tests at the same prefix

1. **At $L < \log(5/4)$ every required action wins strictly.** If one action had at most half the probability, its reciprocal would contribute at least two. The remaining three contribute at least one each. A rival can have at most the remaining probability. The threshold is sharp at $(1/2,1,1,1)$.
2. **If one presentation loses the distinction between requests, $L \ge \log(3/2)$.** Identical conditional distributions in the typed pair force $a+c\le 1$ because the two required actions differ. Thus $1/a+1/c\ge 4$ by $(a-c)^2\ge 0$. Two other reciprocals add at least two. Equality occurs at $(1/2,1,1/2,1)$. If both presentation types lose this distinction, the sharp bound is $\log 2$. This gives a reason to preserve instruction information when removing redundant visual detail.
3. **No local success certifies a complete reply.** A greedy writer may never reach that prefix. At a first wrong action, including a premature stop, the correct action cannot have more than half the mass. Therefore each such path incurs at least $\log 2$ nats of total loss evaluated on its correct prefixes. Summing across complete paths gives an upper bound on the number of first mistakes. It requires unnormalized path totals and matching legal actions. An external decision cap, rendering failure or change of probability law needs its own check.

The [12 checked results](proof.json) use real numbers and the stated mass assumptions. They do not identify the answer, prove the model minimizes the loss or certify finite precision near the thresholds. The logged count below $\log(5/4)$ is a training diagnostic. Only free answers enter the effectiveness comparison.
