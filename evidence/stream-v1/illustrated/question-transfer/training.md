# Training a small visual reader on questions from two sources

Freeze this recipe before assembling either training book. The articles,
handwriting, illustrated lists and demonstration exclusions are in the
[selection](selection.json). The source program originally requested
6 GiB on a host check limited to 5. It exited before opening the roster.
The completed pass used 5 GiB. The study plan permits 7 GiB for source work.

## Common examples and calibration

Rebuild the [preceding source](../boundaries/training.md) after all new
family, literal question and absent-title exclusions. Also block the
previous water regression question. Keep the resulting training rows in
the same order, and the entire development table unchanged between the
two treatments. Only training families supply substitution strings. No
evaluation data are eligible for model selection.

## Matched extension

Add exactly 1,048,576 paired exercises using a separate seeded pseudo-random
sequence (419825). In units of 65,536 use five units on single Chinese
characters, three on alphabetic English words, two each on definition
and pictured quotation requests and two each for the first and second
of a pair. Use equal numbers of questions in both languages per task.
Sample each title uniformly with replacement from applicable training
entries. On competing items use two distinct families from the same
pool, half Chinese characters and half English words.

One treatment uses the existing handwritten training generators (short
request, optional lead and trailing clauses, choice of two terms). For
competition use the existing generator with its random choice forced to
the designated position. The other fills a [teacher request](teacher.md)
drawn uniformly from the distinct accepted strings for each language and
task. Introduce the same title and, where relevant, competitor in both.
In three quarters of teacher draws drop the paired quotes or brackets
immediately enclosing the stand-ins and, for questions in Chinese, remove
spaces immediately beside them. Allow a request to contain more than one
exact occurrence of the desired title. Sum the probability of all its
exact occurrences within either input field. Reject both exercises and
resample together if either goes beyond the earlier length limits, matches
a held prompt, or has a missing subject. Keep repeats and count them.
No likelihood, model response or manually judged question quality enters
sampling. These are title-location exercises, not answer supervision.

## Cost and decision

Use the same visual network, 82,882 learned parameters, initial tensors
and AdamW schedule as the previous trial. In each of four epochs all
matching pairs go through the same minibatches (at most 256 rows), with
the larger length rounded up to 16 cells used for padding both. Hold the
order, update count, batch shapes and padding cost fixed. Report actual
unpadded cells and duration separately. Check every title, occurrence,
pixel feature, exclusion, initialization and batch before either fit.
Select each run by its lowest equal-example development negative log
likelihood, earlier epoch first. Run the control before the student.
Use the [registered decisions and resource limits](plan.md). Keep the
entire original writer and its eligible indices unchanged. Neither the
teacher nor a training generator is part of the deployed reader.
