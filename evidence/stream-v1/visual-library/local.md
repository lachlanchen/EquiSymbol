# A wider local edition for reading Chinese characters

The research edition sets whole families aside. Even common titles can disappear. In a check of 水火木金土天地人日月, eight titles opened and two were absent. A person looking up 水 or 木 should also have access to the source books already on the machine.

This is a separate, opt-in reference for looking things up. Its illustrations and notes can overlap with evaluation texts. No training, validation, held-out measurement or historical reading score uses this edition. The [research shelf](../shelf/) remains the default. No user question, model reply or grading record enters the index.

## Sources and selection

Use the five source dictionaries in [ILM-Etym](https://github.com/lachlanchen/ImagizedLanguageModel/tree/main/datasets/ilm_etym). Preserve separate addresses for Unihan, Make Me a Hanzi, English Wiktionary, the *Shuowen* and Duan Yucai’s commentary. Show an exact entry only after the reader finishes a title. Do not search neighboring titles or replace a failed spelling. For titles outside the additional edition, retain the regular shelf. Use only the ordinary page reader to select what to return.

Take historical pictures from the six EVOBC tables. Where a stage has no EVOBC illustration, allow a corresponding Hanziyuan picture from the existing local training inventory. Keep the sources separate. Within one source and stage choose the original with the highest mean cosine similarity to the nonempty ink masks. Compare at native resolution. Source order breaks ties. Never average the pictures for display. The result is one representative per available script category, without a claim about the date of a particular specimen or its relationship to another sign. Keep the original picture key, hash and attribution with each returned row.

Keep the index and pictures private. EVOBC is distributed under CC BY-NC-SA 4.0, Wiktionary under CC BY-SA 4.0, Unihan under the Unicode License v3 and Make Me a Hanzi under LGPL-3.0-or-later. The two classical editions use public-domain texts with Apache-2.0 data. Respect the terms on the local Hanziyuan material. No download from Hanziyuan is required.

## Check before use

Verify each source, each selected image against its byte address, page records on readback and the exact ten existing queries above through the page image and glyph-stream transport. Check for missing stages rather than filling them in. Measure coverage separately from the model's ability to choose rows. Reopening a title or reproducing a picture does not demonstrate that a model understands a question. Keep local demonstrations separate from the [blind comparison](protocol.md).
