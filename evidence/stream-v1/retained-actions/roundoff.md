# Why the first probability check stopped

The [first audit](../../../research/retained_actions/stability.py) stopped before the first result file was written. Its expansion of a page's positive answer probabilities differed from one by more than 0.00004 before the requested normalization. The registered [analysis](stability.md) requires the actual probabilities, decisions and marks from the frozen reader. The [five-reader comparison](check.json) had already closed and the application choice was fixed.

An [instrumented replay](../../../research/retained_actions/roundoff.py) restored the five original models. It followed the recorded English and Chinese picture order from the last progress marker to the first affected output. The nineteenth Chinese input, with the original reader, had 79,920 active quotation addresses. Reapplying the CPU's single-precision log softmax to the original logits gave exactly the same log probabilities, bit for bit. The quotation probabilities evaluated in double precision from these logs summed to 1.0000639244. The total across all positive branches was 1.0000639468. Re-evaluating only the quotation softmax in double precision on the same inputs made the total 1.0000000242. The [measured residuals](roundoff.json) include branch masses and a hash of the inputs.

## Check on every forecast

For each quotation window take the original unnormalized scores and replay its log softmax in both precisions. Require bitwise equality between the single-precision replay and stored forward values. Let $d_w$ be the difference between the two resulting probability sums in window $w$. With quotation probability $q$, conditional window weights $p_w$ and original total $T$, test

$$
\left|T - q\sum_w p_w d_w - 1\right| < 0.00004.
$$

Record how often the original check stops, the largest residual and the residual after accounting for the measured softmax difference. This additional computation only attributes the discrepancy. Keep the measured single-precision logs for the entire analysis. For all alternatives continue to use the single positive normalizer $T$ as specified. Retain the original refusal probability. Compare the unnormalized winner's mass to the production score within $10^{-10}$. Require the same positive winner and actual refusal decision after normalizing. Preserve the original relative entropy check, strict decision certificate and every frozen packet. Report any remaining failure. Neither the model, its inference function nor any answer is changed.

The first process exited with status 1 after 126 seconds, 124.071285 CPU seconds, 3,740,835,840 bytes peak memory and zero swap. Invocation `6cc4870b5be146caac755edb841907e6`. The SHA-256 of its log is `f90e9999e1123433a88986e6e411460ecffb1fe50e594082efd078fa6842ce1a`. The [trace](roundoff.json) binds the unchanged source of that attempt. This repair applies to the descriptive analysis only.
