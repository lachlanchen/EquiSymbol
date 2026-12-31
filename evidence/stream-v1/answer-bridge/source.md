# Reading a second page with the first answer

The [earlier worked example](../retained-answers/#a-worked-example-in-two-languages) put the reader's replies back into a question. The English calculation succeeded, while the Chinese answer repeated an operand. The [new number reader](../return-value/) can retrieve and subtract on the same page. We need an independent task where the first answer identifies what to ask about on another page. A useful second answer can still come from a bad first reading.

## Source commitment

Use [MuSiQue](https://aclanthology.org/2022.tacl-1.31/) by Trivedi and colleagues, distributed by the [authors](https://github.com/StonyBrookNLP/musique) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Use their v1.0 archive and authenticate the training and development payloads against the file hashes of the [separate mirror](https://huggingface.co/datasets/dgslibisey/MuSiQue/tree/763b65f844118a148e92bb88e7de5cb191b4c5dc). Store one local archive. Do not read the test examples. Inventory source filenames, sizes and license. Use training questions only for schema, passage geometry, operation and rendering design. Register the experiment before examining development content.

Use MuSiQue-Ans two-hop questions. Separate the task with two supporting texts and a supplied decomposition from answering the original natural question with no decomposition. The decomposition carries information. Neither setting measures retrieval from twenty paragraphs. There must be no title lookup, text search for an expected bridge, supplied answer at either step, or task-keyed rule for answering.

The authors warn that individual source questions in their development and test data can occur in other collections. Screen against the author-supplied single-hop exclusions before any new fitting. Earlier readers used SQuAD and Natural Questions. Audit actual local exposure and exclude potential overlaps from the primary comparison. Keep the scope of each inherited screen explicit. The resulting diagnostic cannot claim an untouched official leaderboard score.

Use CPU only for acquisition and screening, with at most 3 GiB for the archive check, one core, no process swap and under 1 GiB of new storage at this stage. If the source differs from the recorded releases, document it and authenticate the discrepancy before proceeding. Keep raw sources local.
