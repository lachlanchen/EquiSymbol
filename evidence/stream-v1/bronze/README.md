# Reading a recurring mark without erasing it

An unknown mark can have a stable visual identity before it has a name. Each encounter supplies a context. On a controlled substitution test, combining the contexts recovered **235 of 419** repeated characters from their surroundings. Reading the first inscription alone recovered **113**. The reader stores suggestions in a different stream from the pixels.

## What has an answer key?

We used [Hua et al., BIRD](https://aclanthology.org/2025.emnlp-main.1073/) and the [publisher's files](https://github.com/wjhuah/BIRD/tree/785916d6097448b0944c63628dce5b3aae30a107). Of 56 occurrences explicitly marked unknown in the 1,219 training and 134 test lines, only 29 have corresponding artwork. We recorded the 27 absences. Across 46,351 positions both the local and Qwen-compatible alphabets retained every available original. Substituting a different image in each of 24 illustrated lines changed exactly that position. None of the three pictured unknowns in the test set recurs on another test line. The reader preserved all three originals and proposed three readings. Their historical correctness is unknown.

To test inference with verifiable answers, we excluded eight exact repeated lines and used the remaining 126 inscriptions. For each of 925 known character types, we replaced every instance with the same unnamed picture. Other characters stayed visible. There were 4,022 replaced positions in 3,110 streams. Each trial made its own assignment, so the picture carried no stable label across trials. The geometry groups identical bitmaps. It gives no clue to the hidden spelling. Replacing that bitmap everywhere, reversing document order and adding a duplicate changed none of the five ranked suggestions or scores. This test of contextual substitution differs from the original BIRD task.

## How much did the other inscriptions contribute?

The [registered primary group](plan.md) contains 419 distinct types occurring on at least two lines. The system takes six neighbours on either side of the first encounter per line, then collapses duplicate windows. The 2,604 encounters yielded 2,575 distinct within-type contexts. Of 419 answers, 418 were in the output inventory. Each type contributes one vote.

| Evidence | Top one | Top five |
|---|---:|---:|
| All contexts, corrected mixture | 235 | 290 |
| First encounter | 113 | 185 |
| First plus unrelated contexts | 12 | 59 |
| Product without prior correction | 209 | 267 |
| Training frequency | 1 | 5 |
| Counts alone, corrected | 233 | 288 |
| Neural network alone, corrected | 218 | 276 |

Compared with the first encounter, the mixture gained 127 correct types and lost five. The paired gain was 29.1 percentage points (95% type bootstrap interval 24.6–33.9). The gain over exchanging later contexts was 53.2 points (48.2–58.2). The comparison with counts alone was inconclusive, +0.5 points (−2.1 to +3.1). Types share inscriptions, so the intervals do not establish replication across corpora. No top score tied.

Repetition matters. The first-ranked answer was correct for 52/506 singletons, 35/143 types on two lines, 88/152 on three to five lines, 57/67 on six to ten and 55/57 on more than ten. More common types can be easier for other reasons. Across all 925 types the score was 287. Pooling contexts can also erase a reading when one image has several meanings.

## Probability and cost

For prior \(p\) and single-context posteriors \(q_i\), score each reading by \(\sum_i\log q_i-(m-1)\log p\). With conditionally independent evidence and the same prior at each site, this counts the prior once. The [Lean derivation](../../../research/formal/StreamRecurrence.lean) also covers duplicates, ranking reversals and ambiguous images. Its [kernel check](../theory/recurrence.json) does not establish independence in real inscriptions.

The [training-only selection](fit.json) chose equal parts neural and count distributions on 3,205 supported validation positions. The neural reader has 1,181,645 trainable parameters, 8,653 answers and a shared input and output table. It saw two passes of 1,703,549 background targets and twelve of 29,750 task targets on one CPU core in 1,059 seconds. The three model files occupy 4,977,028 bytes. In [independent replay](replay.json), automatic grouping recovered the same ranked answers and codes for all 925 tests. The median call took 5.38 ms with decoded input streams and loaded weights. The two complete commands took 3.18 and 3.82 seconds. No GPU or remote service was used.

## Using the reader

On the research workstation give each inscription its own native file or framed PNG. A given sign must have exactly the same image across files. Only the pixels enter the matching rule.

```sh
python -m radial.stream_sign_readings first.eqg second.eqg --output readings
```

The new directory contains the original streams, the sign at its original resolution, a separate candidate sheet and stream per sign, and a JSON index with locations and relative log scores. Use `--separate` for document-specific readings. A shape without readable neighbours retains its image without a guess. The compact model lives at `.local/stream-v1/bronze/model`. The [fit](../../../research/train_stream_recurrence.py) and [training protocol](learner.md) document its construction.

Add `--inscriptions` to the [browser command](../desk/README.md) for a collapsible panel below a mixed stream. A visible newline separates inscriptions. Tables are bounded to 2,048 cells and 32 distinct images in this panel. The suggestions assume early Chinese context. [Four browser exports](desktop.json) verified that a repeated example, reversed example, original pair and single inscription retained their input bytes and produced the recorded candidate file. The language generator never receives these guesses as facts.

[Original audit](sources.json) · [Test addresses](episodes.json) · [Frozen responses](freeze.json) · [Full results](result.json)
