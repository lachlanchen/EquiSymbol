# Can a short visual reader learn the wording of requests from a larger model?

The last [boundary reader](../boundaries/) answered 13/64 Chinese
illustrated questions from typed input, compared with 29 for its predecessor
and 30 for the language model. Forcing an address in the catalogue gave
128/128 wrong page returns when no title was listed. Keep the exact lookup
and allow failure. Change how the training questions are obtained.

## Intervention

Use a local frozen Qwen3-VL-2B-Instruct to write bilingual request *frames*.
It receives general tasks, styles and a stand-in term. It receives no
evaluation item or dictionary answer. Reuse only requests containing
exactly one hole in place of the term. Remove overt slot punctuation in a
fixed subset. Put different real training titles into these frames and
teach the existing 82,882-parameter visual reader to locate the corresponding
glyphs. No teacher weights, generated facts or question patterns enter
the learner at inference. A matched fit replaces the new frames by
the existing source of artificial contexts. Match title, family, example
counts, initialization, schedule and selection rule. Report differences in
cell counts and updates. Published prior visual and spelling readers are
also controls. Freeze source, data, fit and generation separately.

## New requests before training

* Continue the previous [title screen](../boundaries/selection.json).
  Exclude its complete family and question lists and every prior
  drawing address. Use the training index for illustrated questions.
  In the same order select the next 128 eligible two-picture families
  with a separate drawing. If there are fewer than 96, use the available
  ones descriptively. Also take 128 further eligible typed-only families
  from original illustrated fit pages with two stages, a reading,
  meaning and derivation, ordered by the hash of "new-typed/" plus head.
  Exclude the five recently demonstrated forms 山水鸟鳥保 and their families.
  These heads can be familiar to the frozen generator, which sees the same
  entry if the address is right. Report the actual overlap.
* Each illustrated family has Chinese and English typed requests in a
  new collection of phrasings. Ask for the character, its pronunciation,
  two specific drawings in the given order and its origin. Alternate
  the ordering of the stages by family. Use further paired requests
  addressing first and second referents on the typed-only set. Ask the
  questions about supplied drawings in the first set in alternating
  languages. Identical drawing-only prompts may repeat with distinct
  image inputs. No exact typed request in new training. Requests written
  for the experiment do not represent a random sample of conversation.
* Use the next 128 previously unused listed English MS MARCO development
  search questions and the next 128 unlisted under the same eligibility
  and order. Include any remaining DuReader development questions
  satisfying the title rule and exclusions only as a separate diagnostic.
  No search question or answer from these sources in training.
* Use an independent 128 English origin families from the remaining
  original test index under the prior rule. Ask in both languages. Keep
  this index out of training. Include the previously missed water question
  only in a separate regression check. Retain all failures. The expanded
  interactive sources never enter the measurements.
* In a second check use each typed-only Chinese request with its subject
  replaced by the next character, keeping every other cell fixed. For
  this check score only the literal address of the new subject. A
  two-question success requires the original and replacement.
  Use disjoint adjacent pairs for uncertainty involving a second character.

## What changes the application

The primary measure is the earlier joint criterion on Chinese typed requests
to the two illustrated sets pooled by family. Require a majority of complete
replies in each typed language and at least 160 illustrated families.
Require strictly positive lower paired limits in Chinese against spelling
and the matched control. Require a lower limit above −5 percentage points
against spelling on English illustrated answers, Chinese source-supported
answers, listed English search titles and each language of English
origins, and on drawing answers if at least 96. Require at most 5 additional
percentage points of unlisted returns. Require at least 90% correct on both
members of the competing referent questions and on both titles in the
subject-change check. Otherwise keep the current method in service and
report the failure. No consultation of secondary candidates or exception
lists. Do not change the generated text after seeing the index. The
registered measure concerns name, tone, exact photographs, order and
stop. Attested explanation fragments are scored separately. These checks
cannot certify an entire account as sound.

Compute gains, losses and paired differences with 10,000 whole-family
resamples, PCG64(20270107), percentile endpoints. Also disclose results on
the preceding questions as familiar diagnostics if used. Keep raw
user-sourced text, generated teaching materials, model states and
rightsholder images private. Provide public methods and aggregate counts.
No split used for formal evaluation may select weights.

## Resources

One GPU owner, RTX 4090 D, 19 GiB maximum allocation, two CPU cores,
16 GiB host and no swap. Allow up to two hours for request generation,
two hours per fit and six hours for full response generation. Limit other
steps to 1 CPU, 7 GiB host and two hours each. One dry run on synthetic
slots may check GPU arithmetic. Register frame sampling and the exact
training treatment before their respective executions. Retain failed
starts, partial products and prior papers separately.
