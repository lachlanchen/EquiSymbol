# What survives halving a feed-forward layer?

[Design](bounds.md) · [Measurements](bounds.json) · [Independent calculation](../../../research/folded_writing/bounds.py)

The initializer [keeps](../../../equisymbol/folded_writing.py) the 512 largest products of input and output norms among the 1,024 channels in each of two layers. This saves 1,179,648 parameters across the two feed-forward maps. The mathematical criterion is the least total trace of a family of quadratic bounds on the change at fixed input. It applies before any training of the resulting writer.

| Teacher layer (from zero) | Trace for all channels | Omitted trace at fixed width | Omitted if keeping the first half | Largest eigenvalue of the omitted form |
|---|---:|---:|---:|---:|
| 2 | 222.0482 | 99.0476 | 110.2731 | 1.2046 |
| 5 | 254.0077 | 115.2555 | 126.4083 | 1.6011 |

The omitted trace drops by 10.18% and 8.82% relative to keeping the first half. Between 44% and 46% of the original trace still lies in the removed channels. For a unit vector the top eigenvalue limits the error in the update. For a uniformly distributed unit vector the mean **bound** is trace divided by 384, or 0.258 and 0.300 respectively. On the 512 random directions per layer, the actual mean changes were 0.0058 and 0.0067. Summing absolute contributions loses the cancellation between channels.

We reconstructed the norms from the exact integer multiples of 2⁻¹⁴⁹ in the stored binary32 weights. All 1,024 selected indices across both layers matched. Neither cutoff had a tie. The implied spectral limits and the 1,792 evaluations on coordinate axes and random directions use binary64. None exceeded its directional bound. Only the four feed-forward tensors entered the calculation. It took 0.86 seconds after imports on one CPU core. The trace optimum provides a channel selection rule. It cannot establish which initialization gives the best language model after the attention and writing layers are shared and trained.

To check a local copy with the authenticated Shared writer, run `python -m research.folded_writing.bounds` in a fresh checkout pinned to one CPU core with `CUDA_VISIBLE_DEVICES` empty. The command creates the measurement file exclusively, so preserve the published record in a separate checkout.
