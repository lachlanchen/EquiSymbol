# Will the line camera help a reader that did not teach it?

[Public page reader](../../../models/glyph-stream/follow-ink/) · [Choice of view](../print-reading/method.md) · [Earlier design](../print-reading/single.md)

An image can carry both the precise placement of marks and a possible reading of each line. The [camera](../print-reading/camera.md) can choose which to show to the model. Its training answers came from a local adaptation. The reader available in a fresh checkout uses the original language and vision weights whenever a question arrives on its own. Improvement with one writer might disappear with the other. Freeze the entire camera, including the 17,334-byte selector. Use no update learned from the new writer or these answers.

## Compare the two installed modes

Use the page edition with step replay. Supply the question as one image without an accompanying page. This uses the ordinary language weights in both modes. In **Photo**, locate marks and keep the full photograph as the request. In **Choice**, let the camera choose the photograph, the proposed reading, or both together. The choice uses only the pixels of that picture. Keep every original cut and the photograph. Use the direct user path one request at a time, including the ordinary generation budget for each task. Alternate which mode goes first on successive questions and reverse for the second print. Do not reuse answers even where the choice is Photo.

Within each of GSM8K, Ape210K and ARC Easy use the next 128 questions, ranks 17 through 144 after the earlier sixteen single-request examples. Use both views per question. This is a transfer test on a subset of the existing test set, with overlap disclosed. Registration precedes scoring the complete previous comparison and any of these two readers' new replies. Compare the same 768 source images, previous camera features, pre-answer decisions and original output marks by hash. Reopen all answer packets before scoring. Keep private material and output strings local.

## Decision

Use the earlier strict score. Arithmetic needs the correct final number alone on the last line and science the exact label alone. Any failure to stop counts as a miss. Require each question to succeed in both views. Report rates by group and print, changes of success, the fraction of pairs that change across renderings, stops and time from raw image through output packaging. Record the number of input positions and output decisions, all weights and memory in addition to wall time.

A useful **arithmetic** transfer requires a positive lower 95% bound for Choice minus Photo separately on both languages. For a **general** gain on these three groups also require no more than 2 percentage points lost on science. Use 10,000 paired draws over whole questions per group with PCG64 seed 1200403. Require that any identical input choice produces identical complete answer and decision streams in both modes. Always keep the full photograph as the default. If either condition on arithmetic fails, retain the original as the only recommended reading and label the selector experimental. These are printed questions. No claims about handwritten mathematics or a human reading mechanism follow.

Use one core, 20 GiB host, 19 GiB allocated on one RTX 4090 D, no swap and up to two hours for the inference stage. Allow 8 GiB on one core for up to 30 minutes for verification and scoring.
