# Can the native language model read ink without naming the characters?

[Visual context](../) · [Existing language transfer](../transfer/) · [Native decoder](../../assistant/)

**Failure.** Accurate printed readings currently require a table of 34,840 character names and 128 coordinates per visual prototype. In the assistant path each image still has to become a Unicode string before tokenization. On a separate damaged-page experiment the resulting English answers fell to 13/192. Some images do not have a spelling at all. The camera can retain them, yet the language computation has no direct entrance at that layer.

## Test

Keep the original picture stream separately addressable. Learn a variable number of language slots per physical cell. Assign a training token to the cell containing its first UTF-8 byte. One character contributes at most four starts, a word can have fewer starts than ink cells and some starts fall in the middle of a character. Any tokenizer partition of those bytes can be reconstructed by concatenating these ordered lists. A count of zero is valid. No implemented language slot is a chat control. A camera observation stays attached to its cell, including cells with no predicted starts.

Reuse [the original split](../sources.json) with the published task mixture, family groups, sequence order, masks and coarse print variation. Reconstruct each original piece from its authenticated local address and require exact UTF-32 and index hashes. Encode each piece independently for supervision. Withhold the 291 development positions without a training outline from primary per-position scoring and count them as failures in an all-position sensitivity check. Report the original typography, normalization and exclusions. Do not let an unknown training image establish a positive label for the unknown cell. Audit byte boundaries independently. This is a second use of development data.

Start each fit from the same [four-table contextual reader](../field-fit.json) with its Unicode head and prototype table removed. Train on input pictures, with no supplied character or token positions beyond physical cell boundaries. Compare three terminal readouts on the same updates and initialization of the shared layers.

1. An ordinary table with 16,368 output rows.
2. An address in four finite-field projections. Score every legal complete address, including ties. Use no independently concatenated decisions.
3. A learned map onto normalized directions taken directly from the frozen assistant's own dictionary. Its use costs a dictionary lookup and a large multiplication. Report the shared language weights as well as the added parameters.

The number of slots and all within-cell labels must match to count an exact cell. Before evaluating any generated answers select the smaller of the two compressed candidates within 0.50 percentage points of the best development cell rate, or the best overall if neither qualifies. Break remaining ties with the higher rate then the order above. Report count errors, exact per-cell and full-piece recovery, length and slot errors, sequence edit error, output transfer and timing. Never infer unseen-glyph recognition from training-spelling transfer.

## Decision and next use

A useful visual entrance needs at least 95% exact covered cells and fewer learned parameters including the camera than the existing four-table pipeline with its reference bank, counted separately as arrays and as learned weights. Test actual free answering even if this criterion fails. Compare hard addresses and continuous posterior means in embedding space with the original assistant on typed and camera-read inputs. Preserve the native role prompts, answer scope, stops and evaluation grouping. Use [the same 344 questions and 256 translations](../transfer/) for diagnosis. Measure input exchange with the question fixed. In each language require at most three fewer complete articles and at most .02 mean chrF2 loss vs the prior four-table pipeline on divided print, with more complete articles and higher translation scores than exchange. Require all conditions for a user option. No default change follows from repeated development material. Freeze the exact downstream protocol before the first new free answer. If the entrance fails, keep the original production reader, localize boundary and identity errors, and test a separately specified remedy.

One pass over the frozen schedule per method. One RTX 4090 D at a time, at most 21 GiB allocated, 20 GiB host limit and four hours per fit. Material construction and audits use a single CPU core with a 6 GiB cap. No swap for any worker. Store local byte sequences and answer contents privately. Publish method, counts, paired intervals and costs.
