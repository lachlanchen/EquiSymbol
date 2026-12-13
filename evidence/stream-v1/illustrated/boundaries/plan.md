# Reading a word inside a question

The [varied phrasing experiment](../phrases/) produced a wider span than
the English title on all 38 of its remaining lexical errors. A word can be
separated by spaces from *another* word, with no punctuation or explicit
“word” cue. Chinese may have no such boundary. The same finder must read
both.

## Proposed change

Keep its original 82,882 parameters. Teach it to ignore neighbouring
material by varying the two boundaries independently and by replacing
a focal spelling inside longer contexts. Preserve the original source
records and include multiword and multi-character titles. Include
adjacent text from real conversations and book or lexical sources in
training, protecting the evaluation titles as targets. Include the
previous types of requests. No search-question collection enters the
new training. Register the precise mixture, training ceiling, initialization,
optimizer, selection and exposure checks after fixing questions and
before training.

Compare the previous [language model](../../assistant/) spelling a title,
the last [visual boundary model](../phrases/ink.json), and the new one
on the same inputs. The primary comparison is **before** lookup. On
typed requests separately test conditioning a span score on availability
in the appropriate index, without additional fitting. If the highest
span has no page, examine at most the next 31 spans in descending score
order, using the first that has an exact address in the index. Break
ties in row-major order. If none is found keep the original. Retain both
addresses in the log. Assess possible harm from substituting the wrong
page when there is no valid page to find. Do not use membership of
individual test sets in the models.

## Separate the sources

Fix the following requests before making new training examples. Use
the same normalized head and family definitions as in the previous
reports. Exclude previous illustrated and lexical panels and the
earlier paired quotation families. Keep unavailable pairs unavailable.
The input to any method is the original question and any supplied
drawing. Titles and gold fields remain in the scoring key.

* Choose the next 128 available English MS MARCO development title
  families by the [previous pattern and hash](../../../../research/stream_phrase_queries.py).
  Also take 128 distinct normalized titles with no matching entry on
  this shelf using the same order and syntax. Do not score web answers.
  Restrict all real search use to local noncommercial evaluation.
* Use the separate test index for a new exact quotation panel. Rank as
  in the [earlier selection](../../quotation/plan.md), omitting its
  families and older held addresses. Use up to 24 families in each of
  eight sources and ask for the same two types of values in original,
  newly worded requests. Alternate languages. Some groups may be
  exhausted. Report a paired result only with at least 96 families.
  Repeat the second stage with the correct page provided, with the two
  answer spans exchanged and with one unencoded image introduced in
  each span. Use the fixed visual matching reader. Compare stopped
  exact answers on **both** requests per entry. Keep original visual
  answers and the unchanged reader in every comparison.
* From remaining test families use up to 128 English headwords with
  an unabridged origin, restricted to alphabetic spellings of 3 to
  24 letters. Use ascending hash of the normalized name prefixed by
  "boundary-word/". Ask an English question and a Chinese question
  about every English word. Count correct literal titles separately.
* Use 128 remaining two-picture families on the earlier training shelf,
  with typed and drawn questions and contrasting first and second
  referents. Continue the [source order](../phrases/selection.json),
  taking only source drawings and reference images distinct from the
  earlier reservations. Balance English and Chinese and alternate
  drawing order. The earlier reader may have trained on the characters,
  as may the earlier writer. This tests request transfer. On these
  requests check full pronunciation and two ordered pictures, exact
  title, and the earlier source grounding score. Retain the first four
  cases per condition for private inspection.

Keep all previous raw decisions, avoid every earlier exact prompt,
and report any screening shortfalls. The frozen earlier models may
have encountered titles from the training shelf. For the new locator
exclude all selected families and exact prompts from supervision.
Do not equate family exclusions with pretraining decontamination.
Use one read-only shelf per collection. An expanded application index
is reserved for separate interactive use.

## Decision

For a new visual default require a positive paired lower 95% limit
over the previous visual reader on English questions about English
origins. Require a lower limit above −5 points against spelling on
each language of English titles, MS MARCO listed titles, full direct
and drawn answers, direct grounding and both competing requests
correct. Require a point majority of full typed answers in each
language and no more than five additional percentage points of
spurious page returns on the unlisted controls against spelling.
Require at least 96 subjects in each full panel. Otherwise keep the
original default. The quoted answer path separately needs a majority
of pairs recovered, a positive paired lower limit against the previous
visual addresses and at least 90% exact pairs on supplied pages.
Treat marked answers as exact only on pixel identity. Do not switch
to the catalogue-conditioned path by its listed performance alone.
Require a further positive paired lower bound for the two English
title questions combined, with at most two points additional false
page returns on unlisted questions compared with the same raw model,
before offering that conditioning automatically. If no method clears
its test, keep it experimental.

For a paired interval draw families with replacement 10,000 times per
comparison, PCG64(20270106), percentile endpoints. Show paired gains
and losses. No multiplicity correction or independent quality grade
for the prose. Each data or scoring process may take up to two hours,
one CPU, 7 GiB host memory and zero swap. Limit one GPU at a time
to 17 GiB and four hours for fitting, 19 GiB and six hours for
generation. Limit each to two CPU cores, 14 GiB and zero swap.
