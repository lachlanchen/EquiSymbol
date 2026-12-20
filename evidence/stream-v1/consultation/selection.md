# Excluding impossible question pairs before typesetting

The [plan](protocol.md) requires two visible fields with independent answers. The first source pass identified 64 Chinese entries. It was stopped during English selection, before the roster was saved or any study questions reached the reader. Painting every entry spends work on structurally ineligible pairs. In a spot check of the first 30,000 catalogue items, 9,558 contained both source language and source form. In every such case the language already appeared in the source form.

[Selection](../../../research/consultation/choose.py) now applies a necessary condition before rendering each English page. Take **all** allowed ordered field pairs present among the original unabridged facts, including lower priorities. For each, construct the two registered questions using the actual rank and position. Check both values after the same normalization as in the [full test](../../../tests/test_consultation.py). Retain the page for printing if any pair is nonempty, neither value includes the other, and neither equals the headword or occurs in either question. Combine exclusions here into one count. Apply the original full test unchanged to any survivor.

The table constructor can remove a field or merge drawings. An eligible printed field must have exactly one address, so it has the same value as one of the original facts. The earlier check therefore cannot discard a qualifying entry. Checking only the first pair before rendering would be unsafe because a missing glyph or an alias could cause that pair to drop out.

The separate interactive examples ran after the interrupted pass, before the main roster closed. Their prompts were fixed independently and their headings and answers do not enter selection.
