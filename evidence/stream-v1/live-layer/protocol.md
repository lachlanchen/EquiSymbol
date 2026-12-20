# Can the reader revisit the page inside a fast writer?

[Page reader](../follow-ink/) · [Earlier replay](../visual-replay/) · [Layout of the learned intervention](../../../equisymbol/visual_dialogue/page_path.py)

A new page has its own number of visual positions. A different question changes the distribution over them. Capturing a fixed answer step with those positions already in memory could silently carry one reader's page into the next request. Rebuilding the entire computation for every mark is costly. We propose a single cut at language layer 25. The ordinary layer call sees its live page and the current request. The rest of the recurrent computation can reuse fixed GPU operations. The initial pass, dynamic attention, the lookup of a new position and the interpretation of the marks remain live.

This study changes execution only. It cannot repair a reading error. Proceed to paired application timing only if a learned page reader passes the original answer and individual replay criteria. Require its original browser check. Never choose weights by speed or by agreement with the fast path. If no reader qualifies, keep the original general service.

## Numerical acceptance

First compare two interleaved independent sessions, with and without cached turns, on CPU using a small transformer with a nonzero update and the original glyph machinery. Keep the page weights and all writing choices. Reject a missing or extra step. Repeat on the target GPU with the eligible model. Include the public no-page path. Disclose any score discrepancies even if the output is unchanged.

Repeat the 1,260 installed requests to that model on the same original 210 pages. Compare the images through the actual processor, the visible glyphs, intermediate decision stream, feedback IDs and stops, and every scalar of the spatial distributions, with the archived ordinary outputs. Preserve the application's one-at-a-time execution. A difference in any output or map disqualifies this path. Do not open the reference answers or give the fast path new grades.

## Cost

Take the first 16 English and first 16 Chinese articles in recorded order. Include both questions and both pictured and typed requests on the original page (128 prompts). Feed the same already measured input pages and requests to both readers. Run one warmup page per language, then four full passes of each in alternating order. Include page projection, all vision and language steps, the visible decision loop and the returned attention weights. Separately measure reconstruction from raw input, graph construction time and resident bytes. Record synchronized elapsed seconds and available board energy. Compare median complete times on this repeated panel and disclose both distributions. Enable optional GPU replay only with exact output parity and a lower median. Make no claim about general speed on a different device.

Use one GPU, one CPU core, zero swap, at most 19 GiB allocated device memory, 20 GiB host memory and 90 minutes. Preserve the earlier fitted files and all operational evidence.
