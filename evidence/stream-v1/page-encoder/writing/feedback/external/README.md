# Can the visual writer finish unseen translation requests?

The same visual writer finished **468/512** requests when it fed its own printed pictures back into the next step. It finished **4/512** when it used the raw drawings. The printed replies were closer to the corresponding reference translations than to the next translations in the list. A separate native text assistant finished **509/512** and still scored higher in all four groups.

## Screen and sample

The [enrollment record](selection.json) covers 2,000 OPUS-100 English–Chinese test pairs and 1,012 FLORES-101 English–Simplified Chinese devtest pairs. Script, width and prior-panel checks left 1,160 and 814 candidates. We screened both sentences for contiguous 47-character matches, or the complete retained string when shorter, over 9,258,002 print pretraining documents, 7,250,251 ordinary dialogue episodes and text fields from 129,440 illustrated examples. The scan retained letters, marks and numbers and respected record boundaries. It excluded 135 OPUS and 54 FLORES pairs, including both halves whenever either matched. This screen cannot exclude hidden text in photographs, outside corpora or paraphrases.

The [protocol](protocol.md) took the first 128 eligible pairs per corpus by hash without repeating a sentence across the sample. Both directions use the same pairs. Each model had a maximum of 192 actions, including termination. All 1,536 replies were [fixed](freeze.json) before the first reference comparison. Neither an external assistant nor a reference answer guided decoding.

## Correspondence to the intended sentence

Each entry averages sentence chrF2 on a 0–1 scale. It includes spaces after whitespace normalization and case folding, with zero credit for unfinished and invalid replies. Each row contains 128 requests. The Address condition uses the frozen spelling classifier to choose a training stamp for the next visual input. An interpreter reads the resulting pictures again. The inverse column instead allows only a unique name for the stamp and leaves a visible placeholder when ambiguous. The wrong column uses the same Address replies with the cyclically next reference in that group.

| Source → target | Raw | Address | Inverse | Wrong | Text | Address finished | Address exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| OPUS → English | .0011 | .4273 | .1597 | .1629 | .5555 | 119 | 2 |
| OPUS → Chinese | .0013 | .1762 | .1380 | .0115 | .3209 | 121 | 2 |
| FLORES → English | .0000 | .3282 | .1405 | .1783 | .5335 | 108 | 0 |
| FLORES → Chinese | .0000 | .1028 | .0854 | .0163 | .2613 | 120 | 0 |

| Address difference, paired 95% intervals | Minus raw | Minus wrong | Minus text |
|---|---:|---:|---:|
| OPUS → English | .389 to .466 | .231 to .299 | −.162 to −.096 |
| OPUS → Chinese | .143 to .209 | .133 to .199 | −.177 to −.115 |
| FLORES → English | .299 to .356 | .130 to .170 | −.234 to −.176 |
| FLORES → Chinese | .090 to .116 | .074 to .099 | −.178 to −.140 |

The intervals use 10,000 paired draws over sentences. The wrong-reference comparison shares adjacent references and diagnoses association. No human judgment of fluent meaning was made. The result meets the printed transfer criterion. It misses the replacement criterion against text in every group. The text assistant is the stronger choice for typed translation.

## What the pixels establish

The writer copied 476 source cells exactly. It printed 40,481 new marks, of which 9,721 had multiple names in the print bank. Only 51 of the 512 responses had an unambiguous full projection. Even on the remaining 30,760 uniquely named prints, the second neural reading disagreed with the named print on 3,296 marks. The interpretation and the printing rule share a classifier. Display the original drawing and distinguish the literal inverse from the estimate. A separate [choice recording test](../choice/protocol.md) asks how much additional information would identify the selected addresses exactly.

The visual system used 54,752,710 writer, 908,352 camera and 460,117 reading parameters. The independent text assistant used 79,524,480. On one RTX 4090 D, generation workers took [37.14 s](raw.json), [25.84 s](address.json) and [9.67 s](assistant.json) respectively, including restores and recording. Whole-board counter changes were 3.73, 2.84 and 1.64 kJ over the corresponding measurement windows. The two visual arms required a further reading stage. These comparisons provide no speed or energy advantage over the text assistant. The [score ledger](result.json) and [independent recount](verification.json) cover every reply and interval. The [code](../../../../../../research/recount_ilm_external.py) rechecks selection from the original records and match witnesses without another corpus scan. Sentences and individual replies remain private.
