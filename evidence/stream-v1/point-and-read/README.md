# Reading the character that a question points to

The first two English questions ask for the same two forms of 樊. Change the order of the script names, and the new reader reverses the two drawings. Open either answer to download the actual glyph stream.

| Question | Response |
|---|---|
| ![Bronze then seal script](examples/0-standard/source.png) | [![Response to the first question](examples/0-standard/compact/answer.png)](examples/0-standard/compact/answer.eqg) |
| ![Seal script then bronze](examples/1-standard/source.png) | [![Response to the reversed question](examples/1-standard/compact/answer.png)](examples/1-standard/compact/answer.eqg) |

These are the first gain in the fixed English order. The pictures come from Wikimedia Commons. [See the complete sheets, source credits, missing forms and failures](examples.json). The captions follow this particular collection. They do not establish provenance, dating or the evolution of the character.

## What changed

Instead of generating the name of a character, a convolutional reader learns to locate the character on the question. A second output reads the requested script names in order. An equidistant code represents the labels and the alignment blank. The [decision rule](decision.md) accumulates the evidence on up to four locations, allows for dependence between the two tasks and can decline. It consults an optical index of the 1,628 headings. Only an unambiguous row of the open sheet can supply a drawing. The output retains the native image, including shapes without a digital name.

We trained the [247,430-parameter reader](../../../models/glyph-stream/point-and-read/) on 49,152 rendered requests. Labels give a point and an ordered list. The held subjects and drawings were excluded from that fit. The reader sees printed templates for all headings when it searches the book. We used six new sentence frames per language. Each heading receives one frame per language and six different requests across the two languages. This tests new combinations on one reference book.

## Both drawings in both orders

Success requires the right heading, a natural stop and the two exact drawings in order on each question. Each column has 96 subjects. Both prints requires all four answers.

| Reader | English standard | Serif | Both prints | Chinese standard | Serif | Both prints |
|---|---:|---:|---:|---:|---:|---:|
| [8B heading and previous list reader](../named-drawings/) | 45 | 54 | 34 | 61 | 63 | 56 |
| New pointer and list | 96 | 96 | 96 | 64 | 64 | 64 |
| Top point alone | 79 | 94 | 77 | 64 | 59 | 59 |
| Pointer and previous list | 64 | 75 | 49 | 64 | 64 | 64 |
| 8B heading and new list | 66 | 64 | 62 | 63 | 64 | 58 |
| Correct heading and new list | 96 | 96 | 96 | 96 | 96 | 96 |

On the primary standard-print comparison, the improvement was 53.1 percentage points in English (95% paired interval 42.7 to 62.5) and 3.1 in Chinese (−8.3 to 15.6). The intervals resample headings and hold prompts fixed. They cannot quantify uncertainty across wordings. The [replacement rule](protocol.md) **failed in Chinese**. The general desktop reader stays in place.

In an analysis after scoring, two of the six Chinese sentence frames accounted for all 32 failed pairs in either typeface. [泉](examples/21-standard/source.png) is the first character in one such question. The pointer missed it. In the other frame it often read part of the verb at the end. Erasing the title still elicited 54 answers in 192 Chinese questions. All were wrong. English gave none. Missing-form requests produced two wrong quotations in standard Chinese and none in the other three groups of 96. Caption erasure prevented all quotations. Jointly rotating rows and their labels preserved all decisions.

## Cost of this task

The [fit](fit.json) used a single RTX 4090 D for 4,096 updates. Weights and manifest occupy 1,008,361 bytes. The shared visual index accounts for a further 4,812,448 bytes. The original image input also uses a detector with 16,205 parameters. The illustrated book, runtime and fonts are additional. The [compact reader](compact.json) took 1.98 s to load and a median 154 ms per warm photograph on one CPU core. The [comparison](original.json) took 47.70 s to load and 285 ms warm on one GPU. Both answered the separate typed 馬 example with identical packets, taking 49 and 134 ms respectively. These times cover different hardware and models with different supervision. No comparison with general language generation follows.

[Source reservation](reservation.json) · [Independent reproduction](reproduction.json) · [Training set](data.json) · [Physical checks](sealed.json) · [Answers and outcomes](outcomes.jsonl.gz) · [Full comparison](result.json) · [Independent recount](audit.json) · [Lean](proof.json)

The first attempt to run the comparison touched the CUDA allocator before obtaining the card lease. [It ended before loading or producing any answers](before_open.log). The [successful entry point](../../../research/point_and_read/on_card.py) acquires the lease and uses its existing 94% allocator setting. All original evaluation questions and outputs are retained.
