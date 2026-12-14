# One visual position, one optional spelling

[Design](design.md) · [Training](fit.json) · [Development](development.json) · [Language transfer](result.json) · [Continuation](cuts/)

A glyph can be a character from an unfamiliar script, a scribble or part of a larger drawing. This reader keeps the original rectangle and gives it a separate character estimate. Image acquisition, the estimate and language tokenization remain three distinct operations. A failure to name the mark leaves its picture intact.

## Why three digits?

Remove the 2,048 surrogate values from the Unicode range and there are exactly $181\times96\times64$ scalar values. The [reader](../../../../radial/stream_scalar.py) uses 341 output logits and three categorical distributions. Under their product law the three modal digits select a joint mode among 1,112,064 possible readings. The readout has 65,813 parameters. Compared with a shared-direction classifier plus fixed prototypes, the entire reader including the frozen camera uses 2,787,413 values in place of 6,738,948. It has more learned parameters and no prototype bank. The saving is **58.6% of the reader values** or **4.58% including the same 79.52M language backbone**. Neither calculation includes a page cutter.

The [Lean development](../../../../research/formal/StreamScalar.lean) proves the address bijection, normalization and mode property. The last three results concern the choice to keep a picture without making a claim. If a wrong reading costs one, leaving the picture unnamed costs $k$, the known population has mass $1-u$ and the most likely reading within that population has probability $p$, naming it minimizes risk when $(1-u)p \ge 1-k$. Otherwise retaining only the picture is optimal. A uniform error of at most $\epsilon$ on the estimated risks costs at most $2\epsilon$ in excess risk. The assumption that the model gives reliable probabilities requires separate empirical tests. See the [nine kernel checks](../../theory/scalar.json).

## A failure on common print

The single 4090 D run took 30,081 updates over 181,788,543 supervised positions including repetitions and isolated letters. It recovered 1,717,785/1,737,993 covered readings (98.84%), below the 99% requirement. Of 892 positions with no image signal, one was guessed correctly. All 291 without a training index were missed. The test cannot measure recognition of an unseen shape where it supplied no pixels.

On visible positions with distinct images the scalar model gained 3,557 correct readings and lost 16,699 against the original four-table reader. Of those losses, 14,989 involved characters with at least a thousand occurrences in training passages. The most frequent confusion was lowercase l read as a vertical bar, 3,719 times. See the [frequency diagnosis](ambiguity.json). Injecting estimates into the frozen assistant gave 90/192 English and 31/152 Chinese exact replies on separated print. On damaged pages these became 16 and 15. Training on [cuts from real text in continuous lines](cuts/) addressed this difference.
