# Building an assistant training set

The [short continuation run](preview/README.md) could complete a phrase but repeated itself and gave an incorrect word origin. A useful answer has a different objective. It must address the user's request, bind details to the source when available, and end the answer. Follow the [instruction](chat-data-plan.md), [reading](chat-skills-plan.md) and [library](lexicon-plan.md) designs. Freeze the example inventory separately from training.

## Integrity and separation

Read only the 11 completed data releases for spans, passages, reference questions, original visual transcriptions, pictured translation, both translation directions, arithmetic, school questions, curated dialogues, conversations and other instructions. Verify each paired token and index file against its original digest and vocabulary. Verify lengths, speaker boundaries, flags, requests and losses over all episodes. Keep copy supervision away from all assistant and history content. Exposure in a prefix is different from receiving a target loss.

Retain the internal development split determined by the stable family identity. A small task can have zero development families. For each task with fewer than four, complete four with the lowest family digests of its original fit split. Take the union across all tasks so that multiple views of a family move together. Score this as development material only. Before fitting remove any other training episode sharing an exact prefix through **any** assistant marker with development, including hidden-history and tool requests. A prefix starts at the beginning of the episode. In particular, matching boilerplate questions with different visible passages are distinct.

Keep a single instance of any final assistant prompt across tasks in each partition. If the final replies disagree, remove every instance of that prompt within the partition. Count identical and conflicting repetitions separately. Keep the first identical answer by release order above, then task and original row. Count additional earlier-turn exposure independently. This detects literal overlap in the common symbol representation and does not establish independence of paraphrases. Preserve the external [evaluation screen](data-split.md).

## Checks

Audit the two partitions by rereading their indexes and original offsets. Keep the compact row maps and development keys local. Record each issue separately, hash every output, and report counts for each task before scheduling. Retain all available source classes after these restrictions. An incorrect symbol flag, a gap in a file, or a shared family or prefix across the final partitions invalidates the export. No weights are changed by this step. Use one CPU, 6 GiB of memory, zero swap and a 90-minute time limit per pass.

### Small-family correction before training

The first admission pass stopped before producing a training map. All 1,998 Everyday Conversations episodes begin with just four normalized user requests. The rule above would have moved all 1,998 to development. The check requiring representation of every task in both sets caught the empty training group. No generation or optimization had run on these episodes.

For any task with at most four families and no existing development family, take one lowest-digest family and keep the remainder eligible for training. Apply all other exclusions unchanged. This affects Everyday Conversations only. A single held opening is an internal diagnostic, with no claim about the distribution of dialogue starts. Retain the failed setup's digest `346d8f69b9b08164a4f081ad3dc6c198f5e11d73585cbaddf8b0195a32c370d0` and the reason for the correction.
