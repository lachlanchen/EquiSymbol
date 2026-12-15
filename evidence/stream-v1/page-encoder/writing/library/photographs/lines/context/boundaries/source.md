# Names in questions asked by readers

The [observed span errors](../placement/) differ sharply between single Chinese characters and surrounding English. Clipping every answer to one glyph would fix some intervals at the expense of actual words. Test whether a reader can locate a name on a new question in its original wording. This is a transfer test of **span extraction**, separate from meaning, historical correctness and writing.

## Prospective sources

Use the original public titles on [Chinese Language](https://chinese.stackexchange.com/) and [English Language & Usage](https://english.stackexchange.com/). Make source-only requests through [the question API](https://api.stackexchange.com/docs/questions), descending creation time, 100 per page, up to 30 November 2026 UTC. Request up to 12 pages per site tagged etymology, another 12 for characters on Chinese and meaning on English, and 30 unfiltered pages on Chinese. Stop each list when exhausted. A one-result connectivity check on Chinese confirmed only HTTP status, keys and quota. We did not inspect answers or eligible records. Observe [the quota and backoff instructions](https://api.stackexchange.com/docs/throttle) and use cached completions on recovery.

Keep titles, title renderings and actual model outputs private. Publish site, question ID, revision time if available, title and target digests, eligibility counts, selector, response provenance hashes and aggregate outcomes. Keep the link, author and [per-post licence](https://stackoverflow.com/help/licensing) with the local title. Decode HTML entities and use the exact resulting text, without correcting grammar. No downloaded question contributes to training or prompts for another system.

## Three strata

Screen all records before fitting. Keep one-line titles of 12–156 characters with printable characters, no leading, trailing or doubled spaces, and an exact typed ink round trip. Require at least five Latin letters outside the selected interval. These are cues to the script, without a language classification. Require that the full selected string occur only once ignoring case.

- On Chinese, require exactly one contiguous run of basic or Extension A Han characters in the entire title. Separate one glyph from two to eight glyphs. Exclude other CJK ideographs.
- On English, require exactly one pair of straight or curly double quotation marks with a matching closer. Require two to 24 ASCII letters and optional internal spaces, apostrophes or hyphens inside, with a letter at both ends. Exclude Han characters.

This fixes a reproducible marked string, sometimes a quoted clause or an illustration rather than the only possible lookup key. It does not create a gold etymology. Screen for exact ink-sequence repetition against **all** original pointer training questions and the inserted training questions. Exclude repeats and report the check's scope. Reject any collisions in which the original display is missing or ambiguous under the supplied typed alphabet. Do not select by downstream confidence, image recognition or book coverage.

Rank by SHA-256 of the UTF-8 string `boundary-v1/{site}/{id}`. Take the first 128 different case-folded names in each stratum, one question per site/ID. Deduplicate across strata. Report a shortfall in place. Below 64 in any group treat it as descriptive. Keep both repeated and new individual glyphs. The wording is new to this experiment. Do not claim that individual names or general text are unseen by other models.

## Inputs and checks

Preserve a label-free typed stream and two complete unannotated Chromium screenshots per title. Use a 26 px fixed-pitch setting with Ubuntu Mono and AR PL SungtiL GB plus fallback, and a 24 px proportional sans setting with Carlito or Liberation Sans and Noto Sans CJK SC plus fallback. The images omit the site name, answers, selection boxes and highlighting. Record the actual fonts and verify that every image reproduces its recorded digest. The models see only input pixels or the ordered cells. They receive no stratum, split, script, hint about reference length or training-time identity labels.

Freeze every selected input before the next fit and commit its digest. Use the same reader on all strata. The address, chosen stream, boundary and exact interpretation are separate endpoints. Compare transfer on this fresh apparatus to historical screenshots and to clean and ambiguous multi-reference controls. Register the training objective, comparison, decision and ceilings separately. No new inference in this step.

Use a serial source owner. Bound each source phase to 30 minutes, 5 GiB RAM and no swap, with one CPU core for collection and matching and up to two cores for the browser. Store originals once on the local workstation.
