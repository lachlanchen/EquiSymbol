# How far can the feed-forward layers shrink?

We could remove **1,966,080 weights**, or 2.47% of this language model, within the [chosen loss allowance](../thinning-plan.md) at both checkpoints. The remaining 77,558,400 parameters include the compact output vocabulary. This measurement excludes the camera and the optional pretrained partner. All the smaller models lose next-symbol accuracy on aggregate. The result does not establish equivalent conversation quality.

Each change removes the same number of gated channels from each of sixteen layers. A ridge regression adjusts the surviving output projections using training activations alone. It adds no parameters to the retained model. We evaluated each model on the same 26,624 validation targets across 13 collections. Each entry is the extra cost in nats per target relative to an unmodified model at the same step. Lower is better.

| Width | Parameters | Delete, 8,192 | Adjust, 8,192 | Delete, 32,768 | Adjust, 32,768 |
|---|---:|---:|---:|---:|---:|
| 1,728 | 79,524,480 | 0 | 0 | 0 | 0 |
| 1,664 | 77,558,400 | 0.01661 | 0.01497 | 0.02325 | 0.02087 |
| 1,600 | 75,592,320 | 0.03527 | 0.03178 | 0.05187 | 0.04501 |
| 1,472 | 71,660,160 | 0.09259 | 0.07769 | 0.13003 | 0.10978 |
| 1,344 | 67,728,000 | 0.17940 | 0.13951 | 0.24556 | 0.20115 |

With adjustment at width 1,664, the 95% paired source bootstrap intervals were 0.01200–0.01807 and 0.01619–0.02599 nats. All thirteen collections incurred a cost at each step. At the later step the top prediction agreed at 24,443 of 26,624 positions. The correct count fell from 12,890 to 12,861. Measured CPU forward throughput increased from 234 to 268 targets/s. These single-pass timings on a shared workstation do not predict interactive decoding speeds.

The [decision](decision.json) advances width 1,664 with adjustment for testing after adaptation. The other three widths exceed the 0.03-nat allowance. The [eight-bit experiment](../precision/README.md) measures a different saving, the storage per weight.

[Early checkpoint](8192.json) · [Later checkpoint](32768.json) · [Estimator](../../../radial/stream_slim.py) · [Run](../../../research/check_stream_slim.py) · [Proof](../../../research/formal/StreamWidth.lean)
