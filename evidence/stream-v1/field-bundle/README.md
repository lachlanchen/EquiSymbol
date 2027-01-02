# An isolated reading directory

[Application](../../../docs/linked-pages.md) · [Design](protocol.md) · [Verified inventory](check.json) · [Builder](../../../tools/field_bundle.py)

The isolated installation gave the same visible responses as the training checkout on all ten authored examples. Both application processes closed. Repeating the inventory after the trial found no changes.

The 452 files total 173.55 MB. This figure counts their logical bytes even when the workstation uses hard links. The shared [language model](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) adds 8.06 GB and required fonts 76.6 MB. The sizes exclude the runtime and GPU software. No datasets, answer files, browser history or test scripts were needed in this directory.

## Compare the installations

The isolated browser announced its local address in 1.40 s. The CPU command answered the test question with “30 July”. We compared user-visible answers, the actual cited images and downloaded readings. Both times below are seconds for one request through a real local browser, with first use included where applicable. Differences on one short session do not estimate a speed advantage.

| Example | Desktop | Isolated | Reopened |
| --- | ---: | ---: | ---: |
| notice0 | 40.103 | 38.930 | Identical |
| notice1 | 0.160 | 0.178 | Identical |
| planet-en | 0.186 | 0.219 | Identical |
| planet-tw | 0.151 | 0.151 | Identical |
| planet-zh | 0.203 | 0.171 | Identical |
| solutions-en | 0.931 | 0.839 | Identical |
| solutions-zh | 0.710 | 0.754 | Identical |
| translate | 0.695 | 0.717 | Identical |
| work-en | 0.489 | 0.542 | Identical |
| work-zh | 0.478 | 0.497 | Identical |

## Reproduce on the original workstation

Keep the root of the larger checkout, the installed reader edition and its fitted weights. In that checkout use a new directory on the same filesystem. The command refuses an unknown or changed input. Run the absolute command in the new edition after closing other GPU readers.

```bash
export EQUISYMBOL_ILM_ROOT="$HOME/ProjectsLFS/ImagizedLanguageModel"
python -m tools.field_bundle d901efe561d214247447047b427fccd158f6af027fc718057d5e86df0ffae73d new-reader
python new-reader/tools/illustrated_port.py check 551213f0b98f525dd53522f836cb8e255d4f40fd81f1b92804e75516ccd86649
new-reader/tools/ilm-field-studio
```

Keep the hard-linked files read-only in use. Changing one in place would change its source as well. Leave the shared weights and fonts at the recorded locations. The installation checks the existing Linux environment. Copying this directory alone to a different computer will not supply those dependencies.

The first verifier supplied the digest of the installation report while opening its parent trial. That check stopped before assembly. The [corrected verifier](../../../research/field_batches/shipping.py) opens the installation report first, then uses its recorded trial digest. Both original reports remain unchanged.
