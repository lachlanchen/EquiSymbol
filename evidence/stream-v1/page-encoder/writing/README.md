# Answering with original pictures and drawn marks

A [54.75-million-parameter writer](training.md) can take an unnamed picture out of a page, put it into a reply and keep writing. The best evidence for reading comes from changing which picture the question calls for and moving the pictures without changing the question. Continuous drawing is much less reliable. The new writer remains an optional experiment. Use the established language model for translation and the illustrated assistant for historical questions.

The [shared visual writer](reciprocal/) uses 537,019 parameters for reading, drawing and identifying a mark. A complete warm response on one CPU core took 37.6 ms against 841.5 ms for the larger system on 34 requests. It returned fewer marks and recovered both unnamed drawings in both arrangements on just 1/52 English passages. The larger system remains the stronger of the two.

## Can a question select an unnamed drawing?

In each [new English MLQA passage](transfer/protocol.md) two answer spans were replaced with two different pictures taken from books. Neither had a name available to the model. We asked both questions, exchanged the pictures and asked both again. The only successful response was the correct original picture followed by a stop. On **21 of 52 passages** the writer got all four right, against none with blanked questions. The paired 95% interval for the gain was 26.9 to 53.8 percentage points. Admission excluded previously selected question families and contiguous training matches of at least 47 normalized passage characters. Shorter overlaps and paraphrases can still occur. The pictorial subjects had appeared in earlier evaluations. This measures selection and delivery of a picture whose role is assigned for this exercise. It does not establish that the model can interpret its historical meaning.

| Passage arrangement | Language | Text only | With pictures | Exchanged | All four | All four with blank questions |
|---|---|---:|---:|---:|---:|---:|
| One paragraph | English | 52/104 | 62/104 | 64/104 | 21/52 | 0/52 |
| Separate paragraphs | English | 71/128 | 83/128 | 85/128 | 22/64 | 0/64 |
| Separate paragraphs | Chinese | 18/128 | 10/128 | 9/128 | 0/64 | 0/64 |

The [primary criterion](transfer/protocol.md) required a majority and adequate enrollment in each language. No Chinese family passed the original exclusions. The [separate-paragraph study](transfer/two-paragraphs.md) permits a topic cue and does not fill that gap. In the single-paragraph study, the writer included the wanted picture in 69 of 104 answers before exchange but added extraneous material or made another error on seven of those. Both earlier extractors could accept the full pictured inputs of only 11 of the 52 families. See the [results including common support and controls](transfer/results.json).

## What changed on previously examined questions?

The writer generates events from the source ink and the pictures already committed. The [ordinary comparison](generation/ordinary-results.json) gives it the same single-message requests as a separate native language model with different supervision, computation and token limits. These collections have been used for evaluation before. Exact counts include all cases. Intervals resample whole article families in 10,000 paired draws.

| Collection | Language | Earlier assistant | Visual writer | Change in percentage points (95% interval) |
|---|---|---:|---:|---:|
| MLQA | English | 233/512 | 305/512 | +14.06 (+9.57, +18.55) |
| MLQA | Chinese | 108/512 | 81/512 | −5.27 (−8.79, −1.76) |
| XQuAD | English | 595/1,190 | 744/1,190 | +12.52 (+9.47, +15.92) |
| XQuAD | Chinese | 402/1,190 | 334/1,190 | −5.71 (−9.03, −2.08) |

After changing the supplied MLQA passage, exact counts fell to 2 English and 1 Chinese out of 512 per language. On the correct passage both questions were right in 90 English families and 6 Chinese families, compared with 52 and 8 of 256 respectively. Placing question and passage in separate input fields produced 289 and 95 exact answers. In each language we kept the registered single-message score primary.

Short arithmetic fell from 327 to 272 of 640 English questions and from 346 to 49 of 640 Chinese questions. On MGSM the corresponding counts were 8 to 11 and 2 to 1, out of 250 each. Only 2 of 256 translations stopped within 192 decisions. Even before requiring a natural stop, mean sentence chrF2 on OPUS fell from 0.579 to 0.036 into English and 0.307 to 0.004 into Chinese. On FLORES the figures were 0.514 to 0.018 and 0.202 to 0.003. Of 62,030 drawings in the ordinary examination, 58,778 received less than 0.80 probability from the [optional interpreter](generation/interpretation.json). This threshold controls display. Scoring retained the first reading.

## Naming a character and showing its history

The [illustrated experiment](generation/illustrated-results.json) reused 1,024 questions about 256 character families. The combined criterion requires the correct name and pronunciation, both requested pictures in order and a natural end. The story and character can be familiar. Each supplied page contains the actual pictures.

| Evidence provided | Both pictures, earlier | Both pictures, writer | Combined, earlier | Combined, writer |
|---|---:|---:|---:|---:|
| Original article | 950 | 941 | 950 | 572 |
| Stages reversed | 949 | 933 | 949 | 568 |
| Replacement pictures | 947 | 939 | 947 | 574 |
| Question alone with access to the shelf | 805 | 4 | 805 | 2 |

Given the original article, the writer stopped in every case, got 1,012 pronunciations and 630 names right, and met the combined criterion on 333/512 English and 239/512 Chinese questions. In the last row it completed a successful retrieval only four times compared with 853 for the earlier assistant. Without that supplied page, 680 answers reached the limit. The combined score requires the correct retrieval when retrieval is necessary.

An [independent run through the image interface](replay/) reproduced every action and address on 34 requests, with exact GPU and CPU image agreement on 28. The feedback summary missed every reversal of a strip’s interior.

The [generation protocol](free-generation.md) and [sealed emissions](generation/freeze.json) precede the reference joins. All 15,280 responses are included. The archive keeps source texts, drawings and licensed material private. No Qwen language or vision inference participates in the writer or supplies its scores.
