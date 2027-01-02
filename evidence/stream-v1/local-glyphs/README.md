# Giving a writer eight temporary glyphs

[Source check](sources.md) · [Pictures](more.md) · [Design](plan.md) · [Geometry and proof](geometry.md) · [Application](application.md) · [Code](../../../equisymbol/local_glyphs/)

**The same writer can carry an unseen drawing through a change of language.** With eight equidistant temporary addresses it recovered the whole field sequence on 472 of 512 messages using 2,051 learned parameters. Unconstrained rows gave 471 with 16,392. The small frame also improved the wording score. Neither system reliably rewrote the fields when the translation required a change.

## The task

A translator reading a software message may need to return a placeholder exactly. Its spelling or drawing can be new. A local list assigns a number to each distinct field in order of first appearance, and keeps the original glyphs separately. A new picture can take the place of a field. The writer sees the local number when it reads an input and when it reads back an emitted strip. There is no count, order or required-word constraint during decoding. The model can lose a field, add one or move it. Only a predicted local action returns that stored object.

We froze the [542,232,833 parameter bilingual writer](../following-ink/fit.json). We added either 16,392 free parameters or 2,051 with shared geometry. Both variants began at the same rows. The small model learns two 1,024-component centers, two scales and a common bias. The centers and scales act on one fixed regular simplex reconstructed from eight digit embeddings. The frame takes 32,768 bytes in memory. The reduction is 7.99× for the learned additions. Both versions still require the full reader and writer.

The [Lean proof](../../../research/formal/LocalAlphabet.lean) explains why preserving the order of first occurrences and the equality pattern can preserve the entire answer under a change of drawing. A separate result gives equal distances between local symbols. Geometry alone cannot guarantee a correct answer or equal output probabilities.

## Data and training

The [source inventory](census.json) began with 445 installed Simplified Chinese catalogues and 177,038 entries. We separated software families. Remaining material consisted of 16,479 training pairs from 160 families, 3,304 calibration pairs from 23 and 5,165 test pairs from 48. We took the 512 preselected held-out messages. A comparison to earlier bilingual training excluded exact content under the declared checks. Shared templates, translations of similar software and pretraining exposure remain possible. The first census found only six usable pictures. The [second source check](extension.json) expanded that set before fitting.

Both variants used the [same 519 batches](course.json) over three presentations. Each pass contains 311,478 predicted actions including 22,992 local ones. The [two fits](fit.json) took 127.80 s together on one 4090 D, drawing 10.13 Wh for the measurement interval. Peak allocated GPU memory was 7.67 GiB. Weight changes and message text stay on the workstation.

## What came back

| Input | Writer | Messages | Stops | Bag | Ordered | Exact | chrF2 | Prose |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Typed | Original | 512 | 491 | 333 | 333 | 5 | 0.2836 | 0.2404 |
| Typed | Free rows | 512 | 507 | 475 | 471 | 27 | 0.4207 | 0.3467 |
| Typed | EquiSymbol | 512 | 509 | 475 | 472 | 31 | 0.4357 | 0.3631 |
| Drawing | Original | 512 | 503 | 0 | 0 | 0 | 0.1678 | 0.2238 |
| Drawing | Free rows | 512 | 507 | 475 | 471 | 27 | 0.4207 | 0.3467 |
| Drawing | EquiSymbol | 512 | 509 | 475 | 472 | 31 | 0.4357 | 0.3631 |
| Renamed | Original | 512 | 503 | 0 | 0 | 0 | 0.1678 | 0.2238 |
| Renamed | Free rows | 512 | 507 | 475 | 471 | 27 | 0.4207 | 0.3467 |
| Renamed | EquiSymbol | 512 | 509 | 475 | 472 | 31 | 0.4357 | 0.3631 |
| Printed | Original | 128 | 123 | 80 | 80 | 1 | 0.2720 | 0.2334 |
| Printed | Free rows | 128 | 127 | 118 | 116 | 9 | 0.4422 | 0.3733 |
| Printed | EquiSymbol | 128 | 127 | 118 | 117 | 9 | 0.4523 | 0.3788 |

Typed uses ordinary English converted to glyphs. Drawing substitutes images from the registered inventory for input fields. Renamed shifts the picture assignment and preserves every repeated identity. Printed uses a newly rendered image of each of the first 128 ordinary inputs. The camera recovered the exact field list on 128/128. Bag requires the right objects and multiplicities. Ordered also requires the actual order in the Chinese reference. Both require a nonempty natural stop. Exact also requires identical full wording. For chrF2, we recover a drawing's original label **only at evaluation**. Prose removes fields and drawings on both sides. These are character measures.

The frame gave a paired gain of 0.0150 in typed message chrF2 over free rows, with limits of 0.0057 and 0.0243. Exact field gains of 11 and losses of ten leave the two models close. Only 31 of the frame's 512 complete translations matched the whole typed reference. This comparison tests the geometry of the local addresses on one fixed base, with one fit per method.

| Input | Compared with | Gains/losses | Ordered difference | chrF2 difference | Prose difference |
|---|---|---:|---:|---:|---:|
| Typed | Original | 147/8 | [0.2119, 0.3318] | [0.1277, 0.1771] | [0.0986, 0.1474] |
| Typed | Free rows | 11/10 | [-0.0122, 0.0153] | [0.0057, 0.0243] | [0.0050, 0.0282] |
| Drawing | Original | 472/0 | [0.8850, 0.9540] | [0.2408, 0.2954] | [0.1154, 0.1648] |
| Drawing | Free rows | 11/10 | [-0.0122, 0.0153] | [0.0057, 0.0243] | [0.0050, 0.0282] |
| Renamed | Original | 472/0 | [0.8850, 0.9540] | [0.2408, 0.2954] | [0.1154, 0.1648] |
| Renamed | Free rows | 11/10 | [-0.0122, 0.0153] | [0.0057, 0.0243] | [0.0050, 0.0282] |
| Printed | Original | 38/1 | [0.2033, 0.3782] | [0.1426, 0.2201] | [0.1073, 0.1856] |
| Printed | Free rows | 4/3 | [-0.0315, 0.0484] | [-0.0127, 0.0328] | [-0.0185, 0.0290] |

Differences subtract the named control from the shared geometry. The 95% intervals resample whole software families 10,000 times with PCG64 seed 20270103 and weight messages equally within the resulting sample. Limits are unadjusted. A gain requires a complete ordered sequence only in the new writer. The [independent recount](audit.json) checked the message-level comparisons and 40 registered intervals.

## When copying is insufficient

Keeping every source field in order already matches **505/512** target sequences. This rule cannot translate the message, but it is a strong comparator for the field score. The 67 messages with multiple distinct objects, 121 with repeated occurrences and seven changed sequences are overlapping groups. A changed sequence can contain an addition or omission.

| Input | Group | Messages | Original | Free rows | EquiSymbol |
|---|---|---:|---:|---:|---:|
| Typed | Multiple | 67 | 40 | 52 | 53 |
| Typed | Repetition | 121 | 69 | 102 | 101 |
| Typed | Changed | 7 | 0 | 0 | 0 |
| Drawing | Multiple | 67 | 0 | 52 | 53 |
| Drawing | Repetition | 121 | 0 | 102 | 101 |
| Drawing | Changed | 7 | 0 | 0 | 0 |
| Renamed | Multiple | 67 | 0 | 52 | 53 |
| Renamed | Repetition | 121 | 0 | 102 | 101 |
| Renamed | Changed | 7 | 0 | 0 | 0 |
| Printed | Multiple | 15 | 8 | 9 | 11 |
| Printed | Repetition | 29 | 16 | 22 | 22 |
| Printed | Changed | 4 | 0 | 0 | 0 |

Preserving the original list without writing any Chinese gives the correct field sequence in 505 cases. All seven exceptions defeat the frame. Of its 40 field errors, 33 are therefore failures to retain an unchanged list. Among the seven exceptions the frame rendered the original list in six and got the multiset right in just one. Those reference changes include differences in counts. Field order and correct prose are separate questions.

The [physical replay](verification.json) checked 4,992 decisions at message level. The typed, drawn and renamed action sequences including stop matched in 512/512 comparisons with the frame and 512/512 with free rows. This tests reusing an unfamiliar drawing. It supplies no evidence that the system can explain its history or read its pronunciation.

The frame passed the prespecified local comparison. The underlying general translator failed its own deployment check. This extension remains experimental and its output must never be executed as a format string. Twelve of the new comparison checks passed, including both changes of drawings. The repeated field result and failures with multiple fields warrant inspection of every response.

## A real glyph stream in the local application

On a separate authored [English instruction](examples/desktop-double-source.png), the two objects in “Press the first twice, then press the second” were replaced by two historical drawings. The [actual Chinese answer](examples/desktop-double-answer.png) places the original marks after each 按, with 两次，然后按 between them. The two paired strips are available for [input](examples/desktop-double-source.eqr) and [reentry](examples/desktop-double-answer.eqr). Both desktop and phone returned the same marks.

![The first supplied drawing embedded in the original English instruction](examples/desktop-one-source.png)

![The resulting Chinese strip saved by the application](examples/desktop-one-answer.png)

[One drawing](examples/desktop-one.png) · [Two drawings](examples/desktop-double.png) · [Saved glyphs](examples/) · [Browser verification](browser.json) · [Complete measures](score.json)

The first browser check counted a local in-memory image URL as a remote request. Instrumentation found four such attachments and zero page errors on desktop. The completed test accepts URLs from the application and its own in-memory objects only. It observed four attachments on each device. All eight stored inputs and outputs matched when replayed directly. With the new camera two additional packets changed, so the application cannot inherit those two scores.
