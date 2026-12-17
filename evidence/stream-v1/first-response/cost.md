# What limits a first answer?

[Matched paragraph timing](../evidence-geometry/) · [The earlier camera](../visual-phrases/focused.md)

The six-layer reader takes 1/103.69 of the generator's learned entries to locate short quotations. On first visits its median individual requests were only 42 and 61 times faster. Caching earlier pages cannot improve a first request. The previous timing on the alphabetic reader predates the current phrase system.

Measure the current Bound with Focus on the same 32 training records, both printed variants, used in the existing execution check. Use wall time from the original PNG and question string to the returned interval of images and its spelling. Separately collect a breakdown of the main operations using the unchanged reader with function timers, taking the difference between nested calls and charging GPU waits to the function that performs them. Synchronize the whole request as usual. Do not add per-function device synchronizations. Neither distribution of times establishes the fraction of device time in a kernel. Require identical visible answers and locations under both paths and no change in reported interval probability above $10^{-5}$. Include five alternating passes after warming up. Save the full observations locally with a digest. No reference answers or other sources.

Use this diagnostic to choose between reducing visual encoding, reducing movement between CPU and GPU, and reducing work in the contextual reader. Give priority to operations expensive across both printing conditions. A new whole-system comparison requires its own fixed criteria on evaluation records. Use one core and one 4090 D, 20 GiB host, 19 GiB allocated device, zero swap and 20 minutes.
