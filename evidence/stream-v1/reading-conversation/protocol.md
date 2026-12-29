# Does the application carry a question forward?

A user asking a second question about a page should not have to upload it again. The [single-page reader](../document-desk/) can find answers on its first turn. It can also give unrelated text, retain irrelevant ink or stop late. Test the local application's conversation before making a claim about multi-turn use.

## Existing pictured requests

Reuse exactly the [100 registered sets of four CoQA questions](../picture-conversation/requests.json), SHA-256 `bcd0b25cbc3777fde3b3d5cf4d5c8b3a6defb0411235d70d89c1eb8b244246ad`, and the source PNGs with the same printed request, alternate question font, camera angle and lighting. See the [original selection](../picture-conversation/protocol.md) and [publisher](https://stanfordnlp.github.io/coqa/). Twenty English passages per domain, turns one to four. Treat these as a reused development benchmark. The projects have used CoQA before. This is neither untouched confirmation nor an execution of the earlier two-model comparison. Do not tune weights, ranks or prompts on these examples.

## Live application

Use one local 8B companion through the public conversation object and the existing original-weight visual notebook. Pass the page and every question through the lossless positioned glyph reader. Supply neither question text nor transcripts to the network. Use the 2,560-position page ceiling and ordinary pictured conversation policy, greedy glyph feedback, up to 64 decisions per answer. Maintain the full page and its earlier visible questions and feedback only within the current branch. No earlier reference answers or typed model hints. Verify actual visible pixels, decisions, stop and feedback. No writing to public files of source material or individual model output.

* **Intact**. Supply the real photographed page on the first turn only. Continue on each new photographed question with the model's actual state, including earlier mistakes. Count a gap as a failed reply. Do not restart an interrupted conversation with a correct answer.
* **Page only**. Share that same first reply. On each of the three later questions supply the same page but discard all previous conversation state. Reuse a cached page prefix when available. If a prefix must be rebuilt, keep that time.
* **Exchanged**. Run all four original questions in order as a new conversation with the next selected page in the same domain, cycling back from the last. Keep its own prior replies. Measure how much of the performance depends on the right page.

Use the original story order. Clear the notebook between branches and stories. On the first selected story per domain also submit an invalid continuation after clearing the notebook and require a refusal before inference. Record usable responses, actual history positions and memory. Count every capped, missing, invalid or otherwise unusable answer as zero. Announce any failure or change of procedure.

## Scoring

Seal all branches and verify their glyph streams before joining any reference. Use the pinned official per-turn leave-one-annotator-out EM and F1 with an independent recount. Report turns two through four as primary, first turns and all four separately, with domains. Compare intact F1 to each control with a paired, within-domain bootstrap of whole stories, PCG64(512121), 10,000 replicates and two-sided percentile limits. Repeat descriptively for EM. Require both lower F1 bounds positive to claim a history and source benefit. Require at least 95% usable intact answers overall and majority mean F1 in each domain on later turns to recommend the feature for this kind of reading. Report all limitations, including unreliable first turns. Keep a separate fresh-question control in the application regardless of the result.

At most one CPU thread, one RTX 4090 D, no process swap, 20 GiB host limit and 3 h for inference. Up to 11 GiB, one CPU and two hours per verification stage. Account for loading, document and request processing, one-turn first answer reuse and generation. No second serving model.
