# Learning both edges of a title

## Before supervision

The [sealed set](selection.json) contains 1,310 requests. The quotation
panel covers 143 further test families in six source groups, 24 each
except for 23 affixes. Matching roots and named book cases were exhausted
by earlier comparisons. English word history uses another 128 test
families. The pictorial tasks cover 128 further families on the training
shelf. The MS MARCO controls use 128 listed and 128 absent normalized
titles chosen from 579 and 1,371 remaining families under the previous
syntax. Keep the original questions local. The [source](../phrases/training.md)
and usage conditions are unchanged.

The first source pass rejected repetitions of a text prompt across
different pictures. The final selector checks the entire input, keeps
the same question with a distinct source image in 34 repetitions, and
excludes *all* earlier exact prompts, including the drawing questions.
The drawing prompts refer to a pictured character so that the question
also covers inscriptions. Neither pass used predictions.

## Single change to the visual locator

Start the [previous visual architecture](../phrases/training.md) from
the same initial tensors. Keep all of the question types, mixed subject
streams, competing words and approximate source weighting. For every
retained training and development entry add independent left and right
contexts around the exact title. Add four trials per ordinary training
entry and eight for illustrated, single Han character, book and affix
entries. Use four extra trials on each development entry. Alternate
languages. Sample an independent leading and following phrase in each
trial and sometimes include the source name and field to quote. Some
trials include neighbouring words from reader questions, some from the
indexed material. Take the latter from the training shelf, using only
other families permitted in the same training or calibration split.
Avoid accidental question repetition against the frozen prompts.
These examples supervise visual boundaries only. No completions are
invented for the books.

Apply the same 256-cell maximum, 96-cell title cap and original loss
summing over all exact visual occurrences. Discard a request exceeding
the budget. Exclude all preceding and newly selected families as target
addresses. Also discard a target name matching an unlisted control.
Independent surrounding fragments can mention a test spelling. They
are selected without evaluation questions or answer supervision.
Fit with seed 71643 and four epochs of the [same AdamW schedule](../address/fit.md),
selecting by the lowest equal-request calibration loss with earlier
epoch first. Bind the generated tensors, every update batch and an
independent full source-boundary verification before training. Require
all [resource limits and decisions](plan.md) unchanged. No inference
procedure knows the request form or its target.
