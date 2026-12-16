# When the same arithmetic question changes language

Shared gained on translation but lost short answers to the [original writer](../retention/). Of the same 640 questions in each language, it returned the exact answer 251 times in English and 45 in Chinese. The corresponding counts for Address were 283 and 61.

Before choosing an adaptation, examine the saved text and termination of all 1,280 original replies from each of Address, Repeat, Dense and Shared. This is a retrospective diagnosis on a previously used controlled test. No new answer, training, label repair, scoring rule or corpus split.

* Rebuild the original exact grade from the returned Unicode, trimming only leading and trailing white space. All other counts below are diagnostics. Keep only the original natural, valid ending for the conditional response categories.
* Count wrong bare decimal numbers, wrong bare numbers of the reference width, ungraded stops, other responses containing the right number as a complete run of ASCII digits, and all remaining cases. Distinguish wrong answers starting with the right digit and those ending with it. A number in surrounding text might be an operand or an unrelated fragment. This test can provide an optimistic upper bound on what selecting one already present run could repair.
* By operation, length and language, record the five disjoint categories, and by paired family record identical returned text, identical wrong text, both exact, one exact and neither exact. Keep the original task's operation and family assignment. Check the old overall counts. Publish aggregates only.

If selecting a present number cannot close the gap in Chinese, target the numerical prediction itself. Otherwise assess whether the problem is chiefly the requested answer form. Arithmetic on constructed examples is a diagnostic of instruction following and numerical recall. Test any proposed change on new operand families and check transfer outside this task. One CPU core, 2 GiB, no swap, at most two minutes. No model calls.
