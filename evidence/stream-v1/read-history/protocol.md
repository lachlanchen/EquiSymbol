# Read the direction after finding the heading

[Original problem](../surprising-ink/) · [Four prompts](../pictured-catalogue/) · [Public illustrations](../local-illustrations/)

## Problem

The assigned gap reader located the subject of 451 of 488 Chinese and 470 of 488 English requests. For the English questions the optical line reader always deferred to the trained Change point. On 488 requests with entries, 442 headings were found but the complete ordered sequence came back only 270 times. The small direction head was right on 595 of all 976 requests. This comparison was planned after those scores. It uses those same inputs as a development comparison and a separate group of public examples for transfer.

The proposed system consults a general visual model for one decision. Should time run forwards or backwards? It may not name the character, select or supply a drawing, read a catalogue or change a caption. Use the same frozen camera, opening rule, assigned gap checkpoint and caption reader for both answers. Preserve the local reader as a CPU option.

## One intervention

Use the [published four assignments](../../../equisymbol/visual_dialogue/pictured_catalogue.py) with the unchanged Qwen3-VL-8B-Instruct model in the original reader. Present only a picture of the entire question with a generic instruction and two descriptions. Use both label assignments in both line orders. Reuse the same picture state. Choose earlier-first when the sum of the four oriented logit differences is nonnegative, retaining the existing comparison function including its tie rule. Compare against the previous image-only Direction network and a single unpermuted presentation. Record disagreements among the four, orientation swaps, cost and complete bitmaps. Only order can change. No parameter or prompt selection.

On the 976 previous questions use the archived headings and reproduce the old answers, including failures, from the source book. Require every local decision, output image and stop to match the original byte-for-byte. Freeze all responses before computing new scores. For each method check the complete sequence of glyphs from the chosen page including order and stop. For a missing entry require correct heading, missing key and no illustration. Keep all incorrect headings. Compare reading direction on every question, even when an entry is missing. In the user program no direction inference is needed for a missing page.

For a second check use the Commons edition with the original printed sources and captions. Its different inventory prevents direct comparison of raw totals across editions. Take the first 32 basic Han entries with at least three stages ranked by SHA-256 of UTF-8 "history/v1/" plus the character, excluding 水 and 日 which have appeared in public examples. Require no special heading location. Use four questions per heading (two languages by two directions) from eight fixed pairs of new phrasings for each language. Assign phrasing pair and visual style cyclically. Take one fresh observation per request with a horizontal typeface at the existing design size. Freeze the wording and image transformations before reading a question. These are constructed examples of asking for a sequence. The headings and source illustrations can appear in prior research collections. No human performance or natural question distribution is inferred. Publish only licensed or independently authored examples. Show the first heading in both languages, and the first complete and incomplete series if present, without substituting a preferred result.

## Checks before use

Take 10,000 paired bootstrap replicates, PCG64 seed 1200448 for the earlier requests and 1200449 for Commons. Resample whole heading families and, separately, whole phrasing groups. Score all complete available replies in each draw. Also record exact four-reply families, individual headings, correct refusals, orientation, order error among correctly identified entries and requested direction. All 95% intervals are two-sided percentiles.

For recommendation require positive lower limits on **complete available sequences** for the four presentations against the local order reader, by both resampling units in **both** collections. Require no change in any selected heading or missing-entry result and no decrease in complete replies per language and direction pooled within each collection. Separately require positive lower limits against the single presentation to attribute a benefit to crossing. Retain all comparisons either way. No recommendation is made about free explanations or the dates or philology of the underlying drawings.

The public program must return the original marks in a reusable packet, identify the edition and report how it read the subject. Check typed input, token input, glyphs and unlabelled pixels using original public materials. Keep the prior default available unchanged. Report the full cost of the large reader separately from the local one and from shared operation timings.

One 4090 D, 94% allocator ceiling, one CPU core, 20 GiB host RAM for GPU stages and 8 GiB for CPU stages, no swap. Two hours per stage. Keep private original book questions and images and per-item records outside Git. No concurrent heavy work.
