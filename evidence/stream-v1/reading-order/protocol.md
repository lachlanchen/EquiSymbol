# Should we read an English page before or after translating it?

[Reader](../coherent-reading/) · [Writer](../following-ink/) · [Parallel questions](https://github.com/google-deepmind/xquad) · [Original study](https://aclanthology.org/2020.acl-main.421/)

If a reader needs the Chinese name of a place in an English article, a translation benchmark alone does not say whether the system can find it. We can translate the entire page, save its Chinese glyphs, then ask a question about them. Or we can ask the same question about the English print and translate only the selected strip. The first path can reuse a whole page for later questions. The second has less writing to do but must match a question and a page across languages.

## Freeze before comparing

This is a new comparison of existing components using familiar data. XQuAD has been used in earlier project evaluations. Input hashes, alignment of identifiers, article counts, lengths and the number of questions per paragraph were checked before registration. The English and Chinese editions contain the same 1,190 identifiers in 240 paragraphs from 48 articles. No output on this task has been examined. No further learning, reranking, answer expansion or editing. The new writer is still training and its delivery criteria are independent. Base model exposure and near duplicates are unknown.

Use the parallel editions on disk with SHA-256 digests e4c57d1c9143aaa1c5d265ba5987a65f4e69528d2a98f29d6e75019b10344f29 (English) and 691d0b3359bc6b8faa8de931dfdfe21d50a65861ae348e32a0d1a0190b0c8835 (Chinese). For each article take one paragraph with at least two source identifiers. Give it the minimum SHA-256 of the string `reading-order:20270102:` and its first identifier, concatenated. Choose its two smallest question hashes with the prefix `question-order:20270102:` instead. Resolve ties in file order. Keep all such articles. No selection on answers, language difficulty, renderability or length. Use the original picture reader's cleaning and single-column renderer on both passages and all four questions. Do not alter numbers or select an answer by hand. Keep duplicate questions and coincident answer strings and report them. Retain all wording, images and actual output records in private files. Release hashes, code and aggregates.

## Pass the pictures through the actual local system

Keep the terminal [writer](../following-ink/) regardless of the result on the translation study. A failed writer makes this a diagnostic only. Use the independently qualified combined reader with support checking off. Use one shared acquisition of each picture to create a saved pair of observed and proposed strips. The following comparisons all work through these real pixels. No question text, page text or corpus address reaches inference. A reference answer is never passed to either model.

1. **Page first.** Write the complete English page in Chinese. Use the actual joined glyph output as input and locate an answer with each Chinese question. Map the returned interval back to all original English sections that wrote any part of it.
2. **Quote first.** Locate an answer on the pictured English page using each Chinese question. Send the returned glyphs to the same writer.
3. **English question.** Repeat the second route with the original English question, then translate the selected strip. Count English selection accuracy separately for both routes.
4. **Published translation.** Read the pictured Chinese edition with the same Chinese questions. This is an additional comparator with privileged information.

Count missing pictures, rejected inputs, blanks, cap stops and incomplete intermediate writing as failures throughout their path. Save all attempts, including any partially written strip. No correction or selection by a support score. Verify source interval boundaries, reentry of the final answers, the association between each emitted section and its original marks and the exact images of both layers. An input section is the context used by the writer. It does not identify a word alignment.

## Endpoints and interpretation

Score the final Chinese reply against any listed Chinese reference, with the original open reader's normalization. Use exact answers and maximum character multiset F1 including failures as zero. A question switch scores the other output on the same paragraph against the current reference. Both-correct counts are per article. Measure the fraction of questions whose normalized Chinese response could have been copied from the translated page at all. Search for any contiguous normalized reference. Keep exact answers, occurrence and both-correct counts distinct. Count writer decisions, stops, elapsed time for each stage and peak resources. Use 10,000 paired percentile draws of whole articles with PCG64 seed 30270301. Report 95% limits for exact and F1 differences for page first versus quote first, and each against its question switch. Do not credit an order advantage unless both its exact and F1 lower limits exceed zero.

A local reading aid requires the original writer's acceptance, every returned strip to reopen with the same marks, and at least 20% exact answers with strictly positive lower limits for both metrics against the question switch. Check each order separately. Offer both only if both qualify. Treat other paths as diagnostics. Verify the qualifying path or paths on authored pages and real pictured questions in the application and provide a reusable on-disk result. Disclose errors. Repeated testing and translation variation limit interpretation. This cannot establish independent generalization, translation equivalence or a safe factual answer.

One job at a time. One core, no swap, at most 12 GiB host RAM and 22 GiB allocated on GPU0. Keep the intervention under 3 GiB private storage, 170 minutes per stage and at least 48 GiB free on the project disk.
