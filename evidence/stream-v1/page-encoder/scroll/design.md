# A visual question about the whole scroll

The [previous screen](../intervals/sources.md) lost 332 English and ten Chinese questions from [XQuAD](https://github.com/google-deepmind/xquad) because one request occupied more than 960 glyphs. Even within a short question, a 1,024-way start code cannot address ink further down the page. We ask whether the **same frozen 381,666 weights** can see all candidate locations and choose one across the whole page. This is an extension of a previously studied benchmark. It measures which original pixels the model can locate. It does not measure free explanation.

## Source and question

Use the English and Chinese publisher files pinned by [the prior census](../intervals/additional.json). Keep all 1,190 questions in order in each language. Verify the correspondence of article, paragraph and question ID. Retain the existing protected-source checks on every original question and paragraph. Include every legal input, even if no answer up to 96 glyphs has the required visible boundaries. Report all losses. Store individual passages, question IDs, answers and decisions privately.

For each question provide two different inputs to the same reader.

* The publisher's indicated paragraph.
* Every paragraph from that XQuAD article, in the given order with a single ordinary blank glyph between them. Reuse the same shaped glyphs as in the first reading. Supply neither paragraph number nor title. Some articles are excerpts. This construction gives a long page with real distractors on the same subject.

The primary answer is an exact, complete occurrence in the **indicated paragraph** at its correct absolute position. The [earlier literal location rule](../intervals/additional.md) allows multiple occurrences. A prediction in another paragraph with the same visible answer has separate pixel credit. Keep unaddressable answers in the main denominator as misses. Report separately what would be possible by joining multiple glyph spans. Group the bilingual comparisons by original ID. Report the official-paragraph and complete-page lengths, the answer coverage available to a prefix reader and results with both source lengths. Preserve previously eligible short fields and their original appearance byte for byte.

## One frozen model with different reading paths

Fix the trained Shift reader from the [moving boundary comparison](../glance/design.md) before that comparison is scored. No additional fitted parameters or changes to its inputs on short questions. For questions with at most 960 combined cells, run the ordinary reader. The protected coordinate may change format. Check every returned image and position against the ordinary singleton path, with the older batch decisions as a separate numerical check. Make no selection of fitted weights using these answers.

For a longer request let $C=960-|q|$ be the number of passage cells that fit beside the complete question. Require $C\ge384$. Space windows at most $C-192$ apart. Make the first and last edges coincide with the actual page boundaries, allowing the last window to be shorter by up to three cells to keep all starts on the four-cell lattice. Distribute starts as evenly as the lattice permits. Every legal interval of length at most 96 occurs whole in one or more windows. Compute the full legal score band from each window in isolation, using its own positions. Preserve the following decisions.

| Reading | Location score |
|---|---|
| Prefix | Score in the first window alone |
| Confidence | Largest log probability after normalizing each window separately |
| Raw | Largest unnormalized logit |
| Mean | Average logit over windows containing that location |
| Aligned | Average logit after removing window offsets estimated from overlaps |
| Global | One direct pass through the same visual blocks, with analytical rotary positions continued to the required length and the length byte saturated at 255 |

Global uses quadratic attention. Limit this control to 16,368 passage cells. The other long readers support 262,144 passage cells. Report any exclusions explicitly. Repeat with question ink and cross-field matches erased, retaining the field lengths. Emit original anonymous glyphs, never a re-rendering. Resolve ties at the earliest start, then shortest length.

For adjacent windows $i,i+1$ take the mean of $s_{i+1}(a)-s_i(a)$ over all common legal absolute intervals $a$. Starting at zero, sum these differences to estimate the offset of each window. Subtract before averaging. Accumulate in double precision. Verify the algebra on controlled offsets and compare against an independent direct traversal. A local logit has an arbitrary additive constant. Removing it cannot repair a change in the ordering of two answers. Report the root mean squared residual on common intervals after removing the constant.

[Clark and Gardner](https://arxiv.org/abs/1710.10723) train a common normalization over several paragraphs. [Jiang and colleagues](https://link.springer.com/article/10.1007/s10107-010-0419-x) estimate global scores from pairwise differences. Here, one glyph span in the overlap provides two scores for **the same visual answer**. These observations let us estimate offsets of successive views on the fly with fixed weights. Test directly whether the extra information helps.

## Decision and costs

Use both complete-page languages, retaining each question as one observation and resampling entire articles with replacement, 10,000 paired PCG64 draws with seed 834822. Equal weight per question. Give 95% percentile intervals. A claim that offset removal helps requires positive lower limits in both languages for Aligned minus Mean and Aligned minus Confidence. A separate test of usable extended reading requires positive lower limits for Aligned versus Prefix and its own erased question, a lower limit above −3 percentage points versus Global on common cases, and exact short singleton preservation. Keep the reader optional on failure. Report other contrasts, responses on long paragraphs, questions whose every answer is beyond the initial window, the fraction of questions with both languages correct and results on disjoint answers asked of the same image. These are diagnostics. The eight questions without legal short locations in the earlier census receive no special treatment.

Use three radix-64 factors for the start and one radix-128 factor for the length, with complementary Walsh pairs for each. Check bit corruption below the separate correction radii and re-entry of an unnamed image outside the first window. Compare actual singleton end-to-end times from visible glyphs to protected output for the first 16 long articles' first long request in each language, or all available if fewer. Include both CPU and GPU, one warm pass and three measured passes in rotating order. Report actual model size, address bytes, charged visual input, peak resources and length. No new language model training is required. One device run at a time with one RTX 4090 D, up to 18 GiB allocated VRAM, two host cores, 14 GiB RAM and two hours. One core and up to 5 GiB for each separate preparation, verification, scoring or CPU timing run, up to two hours. No swap. Preserve original archives and all outputs. This procedure tests full visual access under local scoring and one global attention control.
