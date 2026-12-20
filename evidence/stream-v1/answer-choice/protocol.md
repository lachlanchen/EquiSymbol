# Can a pictured request select how to write the answer?

A reader can already work with a question, a marked page or a dictionary entry. Its user still has to choose the writing operation. A good transcription can be the wrong answer when a reader asks to see the original mark. We test one change before inspecting any choices. We learn which alphabet to open from the question picture alone.

## Three actions

* **Write** an ordinary reply from the conversation or page with the visual language model.
* **Quote** one or more original labelled regions from an entry or a printed plate, without editorial substitutions.
* **Compose** a dictionary answer containing explicit typed transcription, with or without quoted regions. This includes requests to type just one field exactly.

The question comes from type, supplied glyphs, or an automatic layout of a question image. No applicant selects a region. For indexed material the visual reader must still locate the headword. A supplied book page takes precedence over that index. An unrecognized layout is a visible failure. No string routing, gold entry selection, answer retrieval on failure or silent retry. Explicit controls stay available.

## Before fitting

Use the visual dialogue, illustrated entry and inline training questions. Exclude conflicting labels and exact normalized question overlaps with **any** evaluation input from the choice fit. Deduplicate by normalized wording and verify printed identity. Rank by the digest of the normalized identity with seed `choice-1`, at most 4096 per class. Give each class the same total weight. This is a diagnostic of a new selector on existing downstream sets, with no claim of independent pretraining data. Use the existing input-only ledgers. Never read their expected replies for selection.

The primary fit also adds a small separately written set of instructional contrasts. Each contains the same subject in all three actions. Within each class give these questions a quarter of the total weight. Report the same fit without that supplement. Freeze all text, roles and screens before feature extraction. Each training question is shown once in a print chosen by digest from normal and lightly distorted alternative type.

Evaluate all distinct held questions from visual dialogue, illustrated entries and inline writing. Keep ambiguous conflicts separate. Count the uploaded plate requests separately, both by unique wording and by usage. Include a new authored set of **24 subjects × three questions**, half English and half Chinese, with common topics and varied natural language. These contrasts test wording transfer to the extent possible with questions written by a model involved in the project. They do not estimate the distribution of customer requests. All sets use both clean and alternative mildly skewed, lossy print. For the authored set also pass the latter through the actual automatic question-image intake. Record unreadable inputs as misses.

## Model and decisions

Use only the frozen trunk's last prompt position at the input to the final ten blocks, using a single question picture with the ordinary visual dialogue instruction. Normalize each hidden vector to unit Euclidean length. The target is a vertex of a centred equilateral triangle with orthonormal columns. Fit two affine scores by weighted least squares in float64 with unit ridge on slopes only. Set each class weight total to the minimum retained ordinary class count. Compare with the same estimator using unit normalized log width, log height, log patch count, log aspect ratio, mean darkness and its standard deviation. Also report constant accuracy under equal action weights (one third). Reconstruct the three-coordinate ridge solution and check score differences and decisions.

Report macro recall, every confusion, and on the new subjects the share with all three actions correct. For the previous three held collections together, give the paired change in macro recall over geometry with 10,000 percentile draws over source groups (PCG64 seed 20261220). Report ordinary and changed print separately. The automatic control may become the proposed default only if each print on those sets achieves 75% macro recall and 60% recall in each class with strictly positive lower paired bound over geometry, and at least 16/24 new subjects correct on **all three requests** in each view including upload. Otherwise retain the explicit operations as the default. No tuning on these results. Correct action selection is necessary for matched behaviour and does not establish that the downstream answer is correct. Test actual browser requests with both page and free answer flows after the downstream releases close. Report failures unchanged.

## Resources

One serial owner. Up to one hour per extraction, at most one RTX 4090 with 19 GiB allocated, one CPU and 20 GiB host RAM, zero swap. CPU selection and reporting each have 8 GiB and one hour. Keep private inputs, activations and unlicensed source pages local. Publish counts, hashes and authored probes. Record all incremental parameter costs separately from the shared backbone.
