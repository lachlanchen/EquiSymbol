# Sharing glyph dictionaries across coordinates

The [first two-stage refit](../option.json) missed the calibration
criterion by three NCCU readings relative to the dense continuation.
Can an extra residual inside the same storage limit preserve these
decisions? This is a follow-up chosen after calibration and registered
before the seven readers see the held handwriting. Keep the old refit,
its negative decision and its test intact.

## One alternative representation

Use the same selected Faces table of 24,956 normalized 128-dimensional
keys. Retain the 16 blocks of eight coordinates. Give even-numbered
blocks one dictionary and odd-numbered blocks another, starting at zero.
Each group now has three stages of 256 eight-dimensional vectors.
Use the [previous Lloyd rule](../dictionary.md) with PCG64(841039) on
the pooled rows within each parity. Do four cyclic coordinate sweeps,
stage zero to two. At each step remove the other two contributions,
assign to the nearest center, replace nonempty centers by their means
and keep empty centers. Verify nonincreasing squared error within
floating-point precision. Save three one-byte choices per block.
This construction uses 1,197,888 address bytes and 49,152 FP32
centroid bytes. Compare with the 12,777,472-byte dense FP32 table
including all classes. Count the entire network separately.

Measure the direct conversion on the original calibration split and
refit once, keeping all choices fixed. Reuse the identical teacher,
draws, losses, optimization, 12,288 steps and final-weight rule of the
[matched continuations](../dictionary.md). No new supervision. Check
the conversion displacement and decision bound on every calibration
record. Test the saved rows against an independent CPU decoder.

## Decisions and limits

Only the terminal refit can qualify. Require all original calibration
conditions against both the dense continuation and selected reader,
including the confidence cutoff, false singleton bound and 1.5-point
margins on each group. Also require at least tenfold FP32 table storage
reduction including discrete choices. Make this decision without the
evaluation labels. A failure leaves the model experimental and the
previous opt-in readers unchanged.

On the same 76,252 inputs, freeze the refit's choices without reference
access. Compare it with Faces and dense, and report the old two-stage
refit as a diagnostic. On the clean STUST set require both character
and writer 95% lower limits strictly above −1.5 points against each
control for an accuracy retention claim. Use the exact original
[10,000 resamples, exchange and source accounting](../plan.md), with
the same hardware and wall limits. These are related analyses on the
same images. No claim of independent replication or multiplicity
correction. Never fit or select a reader using the external scores.
Keep source pixels and the addressable visual stream intact irrespective
of recognition. Report all adverse results. Keep weights and private
images local under the [source terms](../stust/sources.md).
