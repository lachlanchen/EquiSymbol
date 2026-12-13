# Which word does the reader look up?

The new reader localized 114 of 128 English words in English etymology questions,
up from 101 with the earlier visual model. It also lost 16 complete Chinese
answers about typed characters. None of the three registered changes qualifies
as the new default.

The [selection](selection.json) fixes 1,310 requests. An initial guard compared
drawing questions on their wording alone. The amendment admits the same wording
with a distinct drawing. There are 34 repeated prompts by this definition.
Some characters from the pictured training shelf may be familiar to the older
models. The [supervision](data.json) and [recount](verification.json)
exclude the chosen targets from this fit. This is a transfer test with a
mixture of real search questions, written questions and original pictures.
It does not establish general resistance to pretraining overlap.

## Getting to the right page

The first column uses the 79.5M language model to spell a lookup. The next two
use the same 82,882-parameter visual architecture, trained with different examples.
The last takes the first exact catalogue hit among up to 32 candidate spans
ranked by the new model. All four share the writer and picture vocabulary.

| Measure | Spell | Previous visual | New visual | Condition on catalogue |
|---|---:|---:|---:|---:|
| Listed search titles /128 | 104 | 126 | 127 | 128 |
| Unlisted search titles /128 | 100 | 128 | 128 | 0 |
| Wrong pages returned on those unlisted requests /128 | 17 | 0 | 0 | 128 |
| English titles, asked in English /128 | 118 | 101 | 114 | 128 |
| Same titles, asked in Chinese /128 | 118 | 108 | 108 | 128 |
| Both questions correct on a title /128 | 108 | 88 | 94 | 128 |
| Both referents correct in contrasting requests /128 | 0 | 127 | 127 | 127 |
| Complete typed illustrated answers in English /64 | 56 | 62 | 63 | 63 |
| Complete typed illustrated answers in Chinese /64 | 30 | 29 | 13 | 17 |
| Complete answers from drawings /128 | 75 | 75 | 75 | 75 |
| Typed answers also citing source content /128 | 82 | 87 | 72 | 76 |
| Both quotations exact /143 | 122 | 105 | 109 | 141 |

Against the earlier visual model the English improvement involved 27 gains
and 14 losses, +10.2 percentage points (95% paired interval +0.8 to +19.5).
Against spelling the change was −3.1 points (−10.9 to +3.9).
Requiring a catalogue hit turned perfect identification of unlisted terms
into a wrong page on every request. In the first four pictured examples
with their typed counterparts, one Chinese request elicited an empty
reference and another was redirected to a neighbouring verb. Their drawing
counterparts produced both images. These are readings of the saved model
surfaces, without a separate semantic judgment of the surrounding prose.
Complete here requires a stop, the character and an attested pronunciation,
both requested images in order and no stray address markers.

## After lookup

With the page given, 141/143 pairs were exact. The same count held when
each answer acquired a new, unencoded drawing. Both images and surrounding
cells had to survive. Exchanging answer spans reduced the count to 136.
With an unrelated page the first response never matched. The second
matched on 54 pages, including 22 origin and 20 component records.
Short fields can agree across sources. No unrelated page returned both
answers. The new reader's 109/143 pairs give 21 gains and 17 losses over
the earlier visual model, +2.8 points (−5.6 to +11.2). The assignment
of a question to a page still limits the complete system.

The [plan](plan.md) specifies the rules and paired resampling. The
[training schedule](training.md) took 41,744 updates on 2,669,812 examples
over four passes (366.2 s, one RTX 4090 D, 1.83 GiB peak allocated).
[Generation](freeze.json) took 582.1 s. See [fit](ink.json),
[scoring](result.json) and the [independent replay](recount.json).
[Replay code](../../../../research/verify_stream_boundaries.py) recovered
5,240 addresses, 1,024 illustrated responses and 2,288 quotation responses
and verified 693 paired intervals. Original surfaces, drawings and search
questions stay local. MS MARCO use is limited to noncommercial research.
