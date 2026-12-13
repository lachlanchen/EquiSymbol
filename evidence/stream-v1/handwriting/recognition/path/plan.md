# Interpolate on the same byte addresses

The [calibration diagnostic](../separation/) shows losses in
handwriting and gains in historical forms after continued training.
Can one **compressed** state retain more of both? Within each
two- and three-stage dictionary, keep the initial and terminal
training states and their common address buffer. Interpolate between
these states at 0, 1/4, 1/2, 3/4 and 1 of the training displacement,
using the same fraction in every floating-point weight and running
statistic. Compute the interpolation in double precision before the
single rounding to the released precision. Keep integer class addresses
unchanged and retain terminal batch counters for the interior points.
Averaging weights keeps the cost of a single network, as in
[Wortsman and colleagues](https://proceedings.mlr.press/v162/wortsman22a.html).
Here the endpoints must share every class address.

## Decision before new inference

Reuse the [three calibration sets](../selection.json), full 24,956
classes and exact threshold and [safety rules](../../../../../research/select_stream_writing.py).
Require a confidence threshold, the composite and three accuracy
margins against **both** Faces and the continued dense control, and
at least 10× compression relative to that FP32 name table, counting
all addresses, atoms and corrections. Verify all endpoint predictions.
Choose the eligible state with the highest mean over the three
calibration accuracies. Break ties by smaller table and then less
continuation. If none pass keep Faces. No parameter search using
external outcomes. No interpolation between two compression schemes
or substitutions of weights across cameras.

Report the solution on the same 76,252 images and controls as
the [main comparison](../README.md). Keep the original answers.
The old two-stage test and the [shared continuation decision](../shared/option.json)
predate this study. Their results remain historical. The external
comparison is a **repeated test** of a development choice. Use
the original aggregates, exposure flags and paired cluster method.
For an optional engineering release require all the calibration
conditions and no loss over 1.5 points in top-one accuracy on any of
the previously reported main clean collections against either
Faces or the dense continuation. Report all differences and
intervals, including the ones crossing this threshold. Report
remaining errors, size of the whole package with and without
the sensor, live CPU memory and median time using the ordinary
readout. Keep Faces available regardless and do not change any
language-model weights.

One CPU, 5 GiB, no swap for 60 minutes per preparation, calibration
or checking phase. At most one 4090 D, 18 GiB live allocator, up
to two CPU cores and 16 GiB host memory, zero swap and one hour
for external emission. Retain all data terms and privacy boundaries.
