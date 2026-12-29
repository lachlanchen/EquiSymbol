# Is the answer visible in a different passage?

With the [native writer](../reading-on/protocol.md), just two of the 512 additional questions had a first reference available as a continuous run in the short retrieved passage or question. Most of this sample lacks at least one required shape. Before changing the model, measure how much of this loss is a property of the cut.

## Frozen data and measures

Reopen all 571 old and 512 additional entries by their original address in the two official DuReader development files. Verify the question, original selected run, first answer and every previously retained alternative against the actual 32-pixel silhouettes. Analyze all the supplied documents for each question. Never access test. No generator or optimizer. Publish only aggregates, software and file hashes. Use one core, up to 9 GiB, no swap, up to an hour.

For each question, retain the original 224-mark retrieval, all windows of the original retrieval search (first 12 paragraphs of each document, first 1,024 characters of each, stride 160, at least 12 characters), and extend the identical window rule to the end of each paragraph and every paragraph. Count exact runs in **passages alone**, in either field and matches achievable by drawing from the union of shapes in a single candidate and the question. The last measure allows reordering and repeats. Count also the union over all those candidates and the question. No punctuation or space normalization beyond the physical rendering. Omit windows that cannot be printed and count them. Keep the original case regardless of outcome. Report first reference and best available reference separately.

Finally count exact continuous matches anywhere in each uncut paragraph and the whole-document shape union. Treat each unsupported source character as a barrier to exact copying. An occurrence in the question is never by itself a hit for the passage. Keep counts by panel and official collection. Count the selected-document flag only as a diagnostic, never as model input.

## Use

The supported fraction is an upper bound on literal copying with the stated actions, not on semantic answers or writing from a learned bank. If full windows add at least 25 possible first-reference spans on the additional panel, try learning to choose evidence on the official training split. If even complete paragraph access adds fewer than 25, prioritize paraphrase or a task with documented supporting passages. Check the primary result again by independent substring and set operations.
