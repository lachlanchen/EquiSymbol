# A camera that sends the language model what it can use

[Which information survives a projection?](../reading-program/theory.md) · [Physical language model](protocol.md) · [Clock and the independent questions](../context-words/fresh.md)

A long page presents many possible readings for each sign. The phrase reader uses the most probable sign's visual feature, the accepted or unassigned shape, and the probabilities of the signs in the **current question**. Its reference implementation also computes a mean of all features and a second set of layout channels from the hard readings. Neither is consumed. Sending that complete state to every downstream reader wastes computation. We test an alternative program for the Bound reader, whether or not it qualifies as a reading option.

## Computation

Retain an exact normalization over every optical class at every site. Store the winner with a fixed tie rule, confidence and acceptance threshold. Recover only the queried probabilities. Pass the winning visual features, language positions and the original physical map to the trained reader. Preserve unknown shapes and a source pixel path. Use fixed staging areas with cleared padding for recurrent shapes, and compile the trained layers once when possible. Keep originally measured dimensions wherever padding would change the calculation. A longer or unfamiliar request may need the ordinary operations. Count all such cases. Never cache a page, a question or an answer between measured calls. No test-time answer correction.

Use one 4090 D, one CPU core, at most 20 GiB each of host and device memory, no swap and at most 90 minutes per GPU job. Verification has one CPU, 10 GiB and 90 minutes. Account for added buffers and initialization separately. Retain the same trainable parameter count, visual vocabulary, spellings and pen. The original signed execution is the control.

## Admission on training pages

Use both prints of the same 32 original training inputs as in the [time study](../reading-time/). Include all pages, long questions and unassigned marks. Warm each implementation on all cases. Use five alternating full passes. Count invalid reads and compare every decision, original rectangle, accepted optical shape, selected position, original and proposed glyph bytes, spelling, unassigned sign and stopping event. Require the same decisions and pictures, absolute discrepancies of at most 0.00001 in optical and interval probabilities, and reductions in median complete pass time in both formats. Report the change, timing distributions and all disagreements. A failed admission leaves the first program in place. Performance engineering on this training material is permitted. Preserve all prior measurements.

## Measured use

After the original two readers, generator and scores are sealed, run a qualified implementation on both prints of all 385 articles including erased questions. Compare to the **first** Bound execution byte for byte on every quoted region, transcription, unassigned sign, interval, camera choice and original page coordinate. Require identical refusals and the same tolerances as above. Any disagreement prevents transfer of scores. Include all 1,540 ordinary and 1,540 control responses. Use the same serial device-synchronized three-pass subset, first 16 articles in each collection, two questions per print. Require every repetition to preserve the same decisions. Report complete median pass and request time, request tail, board and memory costs, including archive decoding of the image from bytes and spelling. No cache or throughput batching. Only recommend the new execution if it reduces the median pass by at least 10 percent in both views in addition to the fidelity check.

This is a second timing comparison on the earlier panel. Keep the original result. Require the [earlier per-collection quality, sensitivity and speed criteria](../context-words/fresh.md) before claiming a hundredfold saving, as well as agreement on the machine identity and the original method's eligibility as a reader. A faster clock cannot establish better reading. All inputs and replies stay private.
