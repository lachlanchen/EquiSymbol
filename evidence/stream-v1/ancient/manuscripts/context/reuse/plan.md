# Reusing the appearance of a page across questions

In the [CPU test](../cpu.json) packing the language model changed median
latency from 1.65 to 1.57 seconds. In a first-page diagnostic, measuring
the two optical views took 0.77 and 0.28 seconds of a 1.37-second request.
The drawings in the question change. The ink on the page stays fixed.

## Intervention

Keep a record of the 512 original and 142 handwriting coordinates and ink
flag per distinct page raster in order of first occurrence. Bind the records
to this page's ordered pixels and the live model. Have the client return
the record on another request. Reject any unauthorized field, stale page,
reordering, truncation or change of a single channel. Retain no server
page, question or answer. Encode a new question drawing only if absent.
Recompute the language model, attention with null, picture readout, stop
and the protected return of all images, even if only one word changes.
Do not attach an answer or OCR codes to the saved activations.

## Comparison

On the same three first leaves and all executable requests in the CPU
test use the uncompressed native weights, one core, at most 5 GiB host,
zero swap, no GPU, one hour. Time each full invocation and the same
request with the record, including authentication. Alternate which runs
first. Count the one-time record preparation and payload bytes separately.
Reread both portable replies and require the same action sequence, stop
and exact image as the live original. Include all available erroneous
answers. Report the largest posterior and log probability differences and
first request cost. Include the three missing repeat cases in overall
accounting. No new claims about accuracy.

Require at least a twofold median paired speedup, complete action and
image agreement, no altered visible source or answer, and successful
tamper tests before enabling reuse at the local desk. Otherwise retain
the original implementation. Changing the optical batch shape can
affect floating point reductions. Finite replay does not establish
equivalence for arbitrary inputs. Verify ordinary and edited replies
and actual downloads separately in the browser. The original command
and evaluation remain frozen.
