# Two questions about one dictionary entry

A reader can open the right book and quote the wrong line. The
[registered comparison](../questions.md) asks for two different values
from each of 64 entries in the test collection. The languages alternate.
Both replies must end naturally and reproduce the requested values after
case, compatibility and whitespace normalization. Punctuation counts.
Each question is a fresh interaction. There is one opportunity to consult
the index. The language model chooses its own title.

## Test collection

| Reader | Right page, both questions | Exact, both | Exact values | Contains value | Ended |
| --- | ---: | ---: | ---: | ---: | ---: |
| [EquiSymbol](native.json) | 40/64 | 1/64 | 26/128 | 33/128 | 123/128 |
| [With Qwen3-VL-2B](with_partner.json) | 31/64 | 0/64 | 7/128 | 45/128 | 104/128 |
| EquiSymbol without index | — | 0/64 | 0/128 | 0/128 | 101/128 |
| Qwen3-VL-2B without index | — | 0/64 | 0/128 | 2/128 | 77/128 |

An independent [recount](replay.json) found that the native reader got
neither value on 18 of the 40 entries it consulted correctly twice.
It returned the other field verbatim on 15 of 128 questions. The
partner often included the value in a longer answer. It did so on both
questions of eight entries. The unassisted model without a book and the
vision partner without a book had different inputs from the book readers.

After a correct consultation we replaced the entry with a donor or removed
it. We reused the original answer when no correct consultation occurred.
No exact test values survived either intervention. The native change over a
donor was +20.3 percentage points on individual values (95% paired family
interval +14.1 to +26.6), but only +1.6 points on complete pairs (0 to
+4.7). The paired criterion failed for both readers. Of the 102 native
answers to a removed entry, 97 matched a training refusal and 99 passed
the broader lexical check. The combined reader had no exact refusal.
The lexical measure can miss a paraphrase or count a quoted word.

| Collection | Native values | Combined values |
| --- | ---: | ---: |
| Hanziyuan | 0 | 1 |
| Shuowen | 4 | 2 |
| Unihan | 0 | 0 |
| English books | 7 | 1 |
| Root families | 4 | 0 |
| Affixes | 3 | 2 |
| Word history | 7 | 0 |
| Word parts | 1 | 1 |

Each row contains only 16 questions. On a separate 64-entry sample from
the training index the native reader returned 31/128 values and both
values for two entries. The combined reader returned 9/128 and no pair.
Entries can be familiar through other writing. These results concern
exact quotation from an available index. They give no independent judgment
of historical accuracy or equivalent paraphrases.

## Costs and checks

For 128 unmodified test questions the sums of request clocks were 46.87 s
for the native model and 186.14 s with the partner, including optical
input and any lookup. Both used one RTX 4090 D. Complete passes including
both collections, stock and intervention controls took 270.6 and 1,243.4 s.
Peak allocated device memory was 435,163,648 and 6,089,811,456 bytes.
The original stop limit was 112 actions. The partner used the previously
selected field-based readout. These timings include different answer lengths.

[Question reservation](../questions.json) · [emission](../../../../research/emit_stream_entry_pairs.py)
· [reconstruction](../../../../research/grade_stream_entry_pairs.py)
· [all results](result.json) · [separate count](../../../../research/check_stream_entry_pairs.py).
The first reconstruction checks prompts, generated actions, source addresses,
UTF-8, stops and image projections. The second starts from archived bytes
and verifies 2,048 logical answers, including 266 reuses, and 28 intervals
across both collections. Private book wording stays with the local archive.
