# Recovering original marks on demand

For 768 questions on English page images, the same visual reader took **18.03 instead of 36.34 seconds**, a factor of 2.02 (paired 95% interval 1.96–2.07). The source of that saving matters for a reading application. A reader can point to a passage while retaining every mark on the original page for inspection.

The [existing comparison](../screen-energy/) supplies the reader, questions, line images and archived decisions. Here the camera keeps its proposal, the original photograph and the ordered rectangles. It extracts unrecognised marks immediately. The deferred reader makes recognised cuts when they are requested. The indexed reader also reuses the measured properties of known shapes and preserves the order and multiplicity of new ones. No score threshold, learned weight or accepted answer changes in this experiment. The [cost bound and its assumptions](footprint.md) describe which source accesses can be avoided.

## Measured on one RTX 4090D

|Pictured input and method|Seconds|Whole-board J|Median ms|95th percentile ms|
|---|---:|---:|---:|---:|
|768 original, eager|36.34|3,310|41.88|71.84|
|Deferred|30.43|2,818|35.12|58.39|
|Indexed|18.03|1,790|22.00|36.32|
|192 displaced, eager|9.59|828|45.23|72.56|
|Deferred|7.99|690|38.45|62.50|
|Indexed|5.09|454|24.65|37.33|

Totals are means of three runs with rotated block order. The meter includes other board activity. The 768-call energy ratio was 1.85 [1.80, 1.90]. On displaced inputs the time and energy ratios were 1.88 [1.81, 1.97] and 1.82 [1.74, 1.92]. Intervals resample matched blocks, keeping repetitions together. These times run from the two encoded images through both answer packets and display text, with one loaded reader. Loading, disk access, web transport and optional full-page export are separate. Requesting *all* the original cuts on both pictures took a median 5.67 ms indexed versus 0.05 ms eager on 72 paired probes. A complete editor or browser can pay that extra cost.

Within device, neither alternative changed any checked material output, availability or evidence location in 2,884 GPU and 84 CPU requests per method. These counts include four warmups each. The indexed maximum probability deviation on GPU was below 0.00000066 and on CPU it was zero. All 48 GPU and eight CPU follow-up comparisons per alternative passed. The GPU control reproduced the archived material returns. CPU and GPU have a separate limitation. On 84 common requests each method produced the same answer hashes across devices, with four changes to the details hash, a change to one shared full-cut check and a maximum probability shift of 0.01526. These changes also occur with eager preparation. Preserve the device when reproducing an edit or confidence score.

On one CPU core, 64 intact calls took 26.32, 25.72 and 24.77 seconds respectively. The indexed speed ratio was 1.06 on intact and 1.05 on 16 displaced calls. The optional GPU path qualifies. These are repeated short printed questions. The result does not measure a language quality gain or the end-to-end speed of a full document application.

[Plan](protocol.md) · [Result and intervals](result.json) · [GPU](gpu.json) · [CPU](cpu.json) · [Matched device check](../../../research/quick_reading/cross.py) · [Implementation](../../../equisymbol/quick_reading.py)
