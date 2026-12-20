# Can a fresh checkout read what the development copy reads?

[Reading a typed page and reusing a mark](protocol.md) · [Earlier public edition](../public-reader/installation.json)

The training checkout has access to local readers, books, original corpora and experimental updates. A user who checks out only a small part of the public project has none of these. Test the same deployed command with all local paths except its base model unavailable.

Select an explicit list of tracked files with the released camera, alphabet, interface and short-answer update. Each path must exist at the selected Git revision. Install them in a new private folder. Link the unchanged model assets, verify them against that revision and keep the original language model in its shared installation. Resolve no packages through the training checkout. Clear existing model caches in the repository from the search path. Use the documented installer offline. Check the exact file closure before and after inference.

On the first typed example from each language in the [interface protocol](protocol.md), require the same displayed marks, underlying decisions, stop, question, rendered page and visual attention as the corresponding installed version of the trained page reader. In addition, import the browser code, check all its served static assets and the ability to load the page reuse interface. The two examples test distribution of the software only. They cannot establish model quality. Require both the single-install check and the independent browser check before advertising a short checkout. Retain the full installation if this fails. Use one CPU with no swap, at most 20 GiB of host RAM and 19 GiB on one RTX 4090 D for at most 15 minutes.
