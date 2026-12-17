# Comparing the cost of reading a document

[Shared reader](protocol.md) · [Original scan study](../document-reading/validation.md)

The original scan experiment times a single complete pass starting at the first request after loading. A slow first request can inflate an apparent gain against an already warm reader. For the additional shared-model comparison, retain the original measurements and repeat the original image comparator warm. This specification precedes training of the document answer models and collection of any validation responses for the scan study.

Restore the same Qwen3-VL-2B-Instruct release on one 4090 D with the original settings, prompts, processor, stops and raw output verification. Use the original 256 image requests, one per document, in the same order for all passes. Run one complete warm-up pass followed by three timed passes with fresh image and question processing on every call. Keep warm-up outputs and time separately. Use the cold study's unaltered question-only answers for the comparator sensitivity test. No parameters, prompts, cases or outputs may be revised after generation. Freeze all four passes with the native outputs before reading document targets.

Use medians of the three whole-pass times for speed, plus individual medians, 95th and 99th percentiles. Count changed outputs against the original image calls and across passes. Report times on the same physical board, retaining all cases, including capped answers and failures. Report both raw and stopped control accuracy across the timed passes. Use the three-request mean within each document for paired accuracy comparisons and show the original first-pass comparator separately. Retain the original exact and ANLS requirements against both raw and stopped answer scores. Require unchanged outputs on both systems throughout the timed runs for a repeatable speed claim. A different warm-up output remains visible.

Use the existing 90-minute allowance, one host core, 20 GiB host memory, zero swap and 19 GiB maximum GPU allocation for this comparison. No target access in the timing code. The paragraph experiment already times three passes for both methods.
