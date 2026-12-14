# Reading a copied strip in its original direction

On the [fixed continuation panel](../replay/), the physical writer could resume from pictures. Permuting the interior of a long copied strip had no effect on its summary. All 44 recorded reversals changed the delivered pictures while preserving the next-action distribution.

## Hypothesis

Redistribute the mean image's weights in the direction of reading while retaining both endpoints. For a strip of n cells, indexed from zero, set the weight of cell i to

    (4n + s (2i + 1 − n)) / (4n²).

Use s = +1 as the candidate, 0 as the original and −1 as the opposite slope. Apply this change only for n ≥ 4. The mean still has unit mass and its weights stay between 3/(4n) and 5/(4n). Count, endpoints and every standalone image remain identical. A contrast between the opposite slopes depends only on the first spatial moment. Compute it by subtracting two prefix sums. Accumulate the byte sums in double precision and round the visual summary once to float32. Check the zero-slope implementation against the original byte summation path.

In exact arithmetic any single transposition of unequal interior cells must change this summary. A full reversal can still be invisible when the first moment vanishes. Exhibit the obstruction rather than relying solely on the replay. Check transpositions through the actual precision used in the controller, including cases where the guarantee can be lost. No added learned parameter or surface label.

## Fixed comparison

1. Use every previously selected [CPU case](../replay/protocol.md), clamping to the original CPU reply at all 44 registered reversals. First require all ordinary trajectory fingerprints to agree. Change the measurement of every previous long lift, including earlier events, and replay each normal and reversed prefix. Count changes in the measured summary, action distribution, next event, actual ink and probabilities. Do not train or shorten prefixes. Use a single CPU core with at most 5 GiB host RAM, zero swap and 90 minutes.
2. Test all three summaries in independent free decoding on the three layouts of the original 1,024 [illustrated requests](../free-generation.md), with the original supplied pages. They require both ordering source pictures and continuing after a lift. Include every earlier score and case irrespective of eligibility. Seal assignment, action eligibility, autonomous marks and stops before reading. Each mode uses one RTX 4090 D, up to 18 GiB peak allocation, 14 GiB of host memory, two CPU cores, no swap and 90 minutes. The unchanged arm may reuse the original archived GPU responses after confirming identical inputs and the observational equivalence of its summaries. Use the existing reader for reported scores. No textual feedback.
3. Report the number of trajectories with an eligible lift before a subsequent action. Count whole replies, head names, picture order and natural stops on all cases. Compare all three layouts correct per request, and grouped 10,000-draw paired percentile intervals resampling families (PCG64 8123454). Report intact scores by language. Retain a directional alternative for automatic use only if it responds to more interior changes, has strictly positive lower endpoints on the combined three-layout criterion against both controls and no decline for either language on the original articles. Otherwise preserve the default and separate interface sensitivity from any improvement in meaning. If the pictured tasks lack any eligible lifts, report the shortage instead of silently changing tasks.

The measurements are developmental on earlier cases. The model was optimized with a uniform interior weight. A null effect of this intervention does not measure training with directional summaries.
