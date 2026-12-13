# A smaller working set for editable character readings

The classifier saved **54,331,392 live tensor bytes** by changing when it
applies the orthogonal transform. We found the same ranked five readings,
decision, proposed text, source bytes and image dimensions on all
7,020 handwriting specimens. Model parameter count and stored weights
are unchanged. This improves memory use and initialization. The timed
calls became slightly slower.

| One CPU | [Expanded](expanded.json) | [Deferred](deferred.json) |
|---|---:|---:|
| Persistent tensor bytes | 86,339,952 | 32,008,560 |
| Process peak after restore, KiB | 907,656 | 670,092 |
| Process peak after all calls, KiB | 907,656 | 828,832 |
| Restore, s | 1.731 | 0.124 |
| Warm singletons, ms per image | 16.24 | 17.65 |
| Batches of 32, ms per image | 16.22 | 17.05 |

These are fresh processes and medians over the same 128 images.
Both include the single-core Torch runtime. The process peak also
includes opening the archives. The [schedule](plan.md) uses three
singleton and five batch passes. The variation between passes is large
enough to preclude a general timing claim.

For the normalized prototype matrix P, Walsh columns W and visual
vector v, either multiply (WP)v or evaluate W(Pv). The latter avoids
a persistent 65,536 by 128 matrix. Orthogonality on the assigned columns
gives exact real reconstruction. An edit by 96 times one class vector
adds 96 to that class alone, more than the largest possible gap of
64. The same operation preserves every component orthogonal to those
columns. These identities also allow different orthogonal codes with
a strict subset of named classes. See the [proof](../../../../../research/formal/StreamBrush.lean)
and [Lean check](../../../theory/brush.json).

In the [full replay](result.json) the largest field change was
4.55 × 10⁻¹³ and the largest reported probability change was
4.11 × 10⁻¹⁵. The eight registered interventions selected the requested
name with both methods. Batching changed a reported probability by up
to 3.97 × 10⁻⁶ without changing a timed decision. These comparisons
reuse the [transfer specimens](../../transfer/reading/), whose actual
reading errors remain. The [raster transport](../carrier/plan.md)
tests whether the activation itself can retain an unlisted form.
