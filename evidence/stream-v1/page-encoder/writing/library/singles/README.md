# When the writer copies a single character

The [writer with a one-character copy target](single.fit.json) correctly answered **872 of 1,024** illustrated questions, against **701** with the original writer and **709** after the same amount of additional training with the original targets. It missed one [acceptance condition](protocol.md). The original policy remains in use.

## What changed

A teacher previously asked the writer to draw many characters it could see. For a drawing with an exact match on the input page, we taught the writer to point to the first matching cell. It could already copy ranges. A new name could now use the same operation as a quotation. This change needs no recognition label at inference. The [training check](training-check.json) decoded all 129,440 programs, confirmed 483,307 substitutions among 1,027,331 actions per pass and compared the intended outputs. Of the substitutions, 416,512 had more than one eligible source position.

Each of the two fits updated 338,630 existing parameters in the same five heads of the 54,752,710-parameter writer, with the same initial values, batches and schedule. Each made 4,263 updates in three passes. The [continuation](continued.fit.json) took 112.9 seconds and the changed fit 117.8 seconds on one RTX 4090 D. Board counters rose by 31.52 and 31.80 kJ during the respective samples. These are whole-board increments. Neither fit enlarges the deployed network.

## Unseen drawings on supplied pages

The [reserve](panel.json) has 128 families per split. A page supports four questions, in English and Chinese with two orders of the period names. At least one requested image per family is new to the illustration training bank by both original pixels and a normalized view. Both are new in 115 families. Earlier visual classification can have exposed some images. The reference spelling and subject may be familiar. The questions use controlled request forms.

A complete answer contains the name and a marked reading, returns exactly the two requested images in order, passes the output checks and ends naturally. Correctly explaining a character's history is a separate question. The primary score uses the existing optical readout. All 3,072 outputs of the three writers on the two intact collections ended naturally.

| Intact pages | Original | Continued | Single | Single minus original, 95% interval in percentage points |
|---|---:|---:|---:|---:|
| Development, 512 | 345 | 348 | 425 | +15.63 [10.16, 21.48] |
| Test, 512 | 356 | 361 | 447 | +17.77 [12.30, 23.44] |
| English, 512 | 394 | 404 | 438 | |
| Chinese, 512 | 307 | 305 | 434 | |
| Both images new, 460 | 332 | 337 | 381 | |
| Family absent from illustrated training, 420 | 241 | 243 | 351 | |
| All four answers correct, 256 families | 95 | 103 | 137 | |

The paired intervals resample families 10,000 times within each split. Against continuation the intervals were [9.57, 20.90] and [11.33, 22.66] points. Matching unambiguous printed cells before falling back to the optical readout raises the original tally to 747 and the continuation to 756. The changed writer remains at 872. Requiring the [correct first character](first.json), a stricter retrospective check than finding it anywhere, leaves 686, 693 and 869 complete replies. All 215 improvements of the initial character changed the first action from drawing to copying.

The two correct images matter independently of spelling. On development pages the single-copy writer gains 11 correct pairs and loses 16, from 430 to 425. Its interval [−3.125, +0.977] points crosses the fixed −3 point limit. On test pages it gains 22 and loses 11, from 447 to 458. Rotating the drawings under their original captions changes all 1,024 answers of the single-copy writer. It returns the requested new pair in 431 and 456 cases. This measures following the page even when the underlying attribution has been displaced.

## Earlier questions without supplied pages

On the [earlier single lookup](../) the corresponding totals are 548, 549 and 863 of 1,024, including page selection. The last writer meets the quotation check on 854 of those 863. It gives the right images 876 times against 885 originally. These questions informed the experiment. The new collections above test writing from an open page. Neither comparison measures uncued expertise.

The [frozen outputs](freeze.json) include 8,192 new generations in 281.6 seconds plus 1,024 unchanged original replies. [Optical readings](interpretation.json), [grades](grades.jsonl.gz), [paired results](result.json) and an [independent check](recount.json) account for all 18,432 scores across both readouts and 35 paired intervals. The first gain and loss over the original on intact pages are at indices 6 and 121 in development and 0 and 20 in test. Source material and raw replies remain private. The first enrollment attempt compared a tuple with its JSON list representation. Fixing that check before training preserved the bytes of both rosters.

[Training code](../../../../../../research/train_ilm_singles.py) · [Decision heads](../../../../../../radial/ilm/singles.py) · [Initial-action check](../../../../../../research/study_ilm_single_decisions.py)
