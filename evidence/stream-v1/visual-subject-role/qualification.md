# Which character does the question name?

[Selection rule](sources.md) · [Screen](screen.json) · [Editorial decisions](qualification.json) · [Collector](../../../research/visual_subject_role/collect.py) · [Checks](../../../research/visual_subject_role/qualify.py)

A single model reviewer read the 1,796 screened questions in the fixed order and selected **583** about one particular written character. The reviewer had seen the earlier desk failure, had access to the words and drew on knowledge of Chinese. No book availability, predictions on this set or reference answers informed the selections. This is an editorial reading. A different reader might exclude requests about a component, admit a comparison or disagree about the head of an ambiguous question.

Source | Original | Screened | Read | Selected | Characters | Several Han | Initial
---|---:|---:|---:|---:|---:|---:|---:
Chinese Language | 702 | 596 | 596 | 241 | 230 | 55 | 15
Search | 136,208 | 670 | 600 | 166 | 155 | 166 | 153
Zhidao | 135,366 | 707 | 600 | 176 | 165 | 176 | 159
Together | 272,276 | 1,973 | 1,796 | 583 | 514 | 397 | 327

Characters counts distinct targets. Several Han counts requests containing two or more Han characters, including grammatical context. Initial counts targets at the first code point. In the two Baidu sources alone, that position covers **312/342** questions. For many English titles the target is the only Han character in the line. Both effects could make a reader look competent with little understanding. Report requests with a competing character before the target separately.

The review distinguished questions about form, origin or components (259), reading or interpretation (181), and other uses (143), chiefly making a word with the specified character. These categories describe a range of uses. They do not judge whether an illustration answers the question. A query for an absent puzzle solution, a name suggestion, or an example verse containing a mark was excluded. Compound or variant pairs with no single designated target were excluded. We enforced a single target occurrence.

The script checks the order, uniqueness and offset of every subject and produces a private decision for each original item. It also checks the hashes of the source and review files. A new collection may differ as posts are edited. [Stack Exchange](https://chinese.stackexchange.com/questions/tagged/etymology) text and the original [DuReader](https://aclanthology.org/W18-2605/) records, including all labels, remain private. Prior projects used DuReader training data. Public titles might also occur in model pretraining. The counts here precede the check for renderable images.
