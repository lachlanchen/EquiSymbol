# A first answer from a printed page

[Study design](protocol.md) · [Training image checks](training.json) · [Full comparison](result.json) · [Implementation](../../../equisymbol/page_flow.py) · [Error bound](https://github.com/lachlanchen/ImagizedLanguageModel/blob/main/references/page_flow.md)

Starting with the compressed image and the question, the reader returned the same cuts on 1,024 images and the same complete response on **4,096 of 4,096 queries**. Every predicted interval, spelling, observed source strip and output strip matched the [earlier reader](../alphabet-attention/). The selected probabilities agreed exactly. This includes both intact and erased questions on 512 documents in two renderings, with no failed request. The calculation used the same 21,156,826 learned parameters. These measurements support changing the implementation.

## Time from bytes to a spelled answer

Each pass covers 128 serial calls in the earlier order. Every call starts from the complete encoded input, without retaining any page or answer across requests. Each result includes evidence pixels and a spelling attempt. All 1,536 timed repetitions matched the saved responses. We alternated implementations on a single RTX 4090 D and report the median of three warm passes. The reference generator times come from the [earlier measurement](../visual-reading/) on this device. Ratios based on total time per pass give more weight to long requests.

| Input | Implementation | Median pass, s | Median request, ms | 95th percentile, ms | Qwen / reader, pass | Qwen / reader, individual median |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Clean | Streamed | 0.610 | 4.75 | 6.79 | 64.03 | 29.25 |
| Clean | Shared plane | 0.446 | 3.56 | 4.61 | 87.47 | 39.02 |
| Resized JPEG | Streamed | 0.670 | 5.18 | 7.82 | 55.47 | 26.36 |
| Resized JPEG | Shared plane | 0.538 | 4.29 | 5.74 | 69.10 | 31.86 |

The speedup over the same reader in this comparison was 1.37 on clean pages and 1.25 on compressed pages. The Qwen3-VL-2B-Instruct parameter ratio was 100.56. Neither time ratio reached 100. The weakest collection had a paired lower limit on exact spelling of −11.33 points on clean pages and −8.98 after compression, below the required −3 points. Comparable quality remains unestablished. A [separate study](../reading-confirmation/) uses new pages.

## How the computation changes

One grayscale plane supplies line measurements, resampling and extraction of original pixels. Compatible PNGs use [libdeflate](https://github.com/ebiggers/libdeflate) and a bounded implementation of the [PNG filters](https://www.w3.org/TR/png-3/). The separable resampler retains the two rounding stages of the [Pillow implementation](https://github.com/python-pillow/Pillow/blob/10.4.0/src/libImaging/Resample.c). The general decoder remains available for other input formats. The optical calculation can skip very unlikely alignments when estimating whether a sequence appears somewhere on a page. The total omission error in that probability is less than 2⁻²⁶ under the specified independent optical law. This is a bound on a feature, with no guarantee that neighboring answer scores will keep the same order.

The first 32 training images and their JPEG versions gave mean times of 4.21 and 5.10 ms over five repetitions per view. Among 550 line grids the values were identical. The match features changed in 2,960 and 2,910 entries, with maximum absolute differences below 1.88 × 10⁻¹⁰. These checks preceded the full comparison.

## Deployment costs

Loading the prior model took 6.39 s. Preparing the additional reader on the same weights took 1.64 s. The three implementation sources add 22,600 bytes. The measured shared library occupied 61,752 bytes. Derived optical values required 37,704,360 bytes per instance. The combined comparison including initialization peaked at 358,970,368 device bytes allocated. During timed passes the peak was 295,160,832 bytes, with both implementations resident. Median board-counter differences around the new passes were 82.50 J and 101.45 J, including checks between calls and any concurrent board use. These are wider intervals than the summed request times. They exclude the CPU. Individual images, replies and application weights remain private.
