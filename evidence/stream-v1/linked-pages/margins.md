# Can the first answer depend on both orders?

[Main comparison](protocol.md) · [Training representations](learning.md)

Before the first held call, record an additional diagnostic. It does not change the update, the requests, the decoder, any answer or the release criterion. Use the model's observation hook to keep the first complete score vector in its original precision, privately, for each request. Verify that all legal maxima reproduce the original first decisions and tie counts. Charge the instrumentation to this experiment and give separate timings for ordinary use. No score is available as an extra decoder input. Compare with the first action of the canonical tokenization of each addressed answer pair only after the complete output freeze. Alternative spellings and token boundaries can give identical visible answers, so record such disagreements separately. Use pairs whose targets are unambiguous, have one line each and have different initial addresses. Report denominators.

For each order ij let sᵢⱼ be the score of the first action for AB minus the score of the first action for BA. The correct signs are +, −, −, +. Write

    d = (s₀₀ − s₀₁ − s₁₀ + s₁₁) / 4

and define the three other coefficients by averaging the same scores against ++++, ++−− and +−+−. Pure picture preference, pure instruction preference and a fixed starting bias all give zero d. The worst signed margin cannot exceed d. If d exceeds the sum of the absolute values of the other three coefficients, all four contrasts have the correct sign. Measure how often it does, the sign errors and ties, and the exact success of the four first actions and the four complete visible answers. Check all legal rivals separately. Positive contrast against just the alternative first address is insufficient to force the winner of a vocabulary with more than two actions.

This diagnostic can distinguish a missing dependence on order from an answer lost to some other high-scoring word. It does not interpret the supervised head as an independent test of the latent objective. Different answers that start with the same action lie outside its scope and stay in every primary measure.
