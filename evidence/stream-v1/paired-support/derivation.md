# What the pair loss identifies

Let H denote a proposed interval in the right place, M a wrong interval on an answerable page and A an unsupported question. A linear output layer produces logits $h,m,a$. Training on individual questions uses the usual log probability of the observed event. During training, two questions about the same pictured passage can also supply a comparison. Consider the assignments HA and AH, each with one hit and one absence. Under a product of two predicted outcome distributions, conditioning on this two-element set gives

$$
 P(HA\mid HA\lor AH)
 =\frac{e^{h_1+a_2}}{e^{h_1+a_2}+e^{a_1+h_2}}
 =\frac{1}{1+e^{s_2-s_1}},
 \qquad s_i=h_i-a_i.
$$

The denominators of the two three-way softmaxes cancel, including their miss terms. This identity concerns a working model of the pair. It makes no claim that questions in a book are independent. The implemented [conditional loss](../../../equisymbol/paired_support.py) is the negative log of this expression. Any scalar added to both scores by an attribute of the shared page cancels exactly.

## What calibration still has to do

Publishing when $s\ge t$ solves a single pair precisely for $s_2<t\le s_1$. If each score may move up or down by $d$, some threshold works for every such perturbation exactly when $s_1-s_2>2d$. Every inversion, including ties, costs at least $\log 2$ nats. This bounds the number of impossible pairs by the summed pair loss divided by $\log 2$ on the **same observations**.

For a nonempty population, one threshold works for every pair exactly when every positive score exceeds every negative score across the population. Correct order within pairs alone allows both answers on a page to pass the same threshold. For example, pairs with scores $(9,7)$ and $(4,2)$ each have margin two but no common satisfactory threshold. A passage-wide shift can put both questions above any prescribed cutoff while leaving the pair loss unchanged. This is why the experiment retains the absolute outcome loss and calibrates on separate pictures.

Every threshold retaining at least one hit is equivalent on these pictures to the smallest observed score it accepts. For H retained correct sites, D correct refusals, P answerable cases and A unsupported cases, maximize the integer $H A+D P$. It orders cutoffs exactly as the balanced score $(H/P+D/A)/2$. The retained-hit floor is checked by integer multiplication. There is no uncertainty guarantee for the cutoff on other page styles or languages. The deployment decision also depends on the model's predicted language.

The [Lean source](../../../research/formal/PairedSupport.lean) and [kernel check](kernel.json) give the algebraic and decision results. They do not prove that training improves accuracy or that hardware evaluates real exponentials exactly.
