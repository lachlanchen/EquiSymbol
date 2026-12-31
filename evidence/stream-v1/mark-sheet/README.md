# Carry the page forward

The two readers reproduced all 1,174 recorded responses and 11,857 returned files. On the matched timing set, the Cited reader took **10.29 seconds in place of 58.33** for two passes through 16 questions on eight pages. The same weights selected the same answers in each comparison.

[Protocol](protocol.md) · [Optical calculation](memory.md) · [Reader](../../../equisymbol/mark_sheet.py) · [Recount](result.json)

## What a second question needs

Consider a photograph of the word *tap*. At the last position a camera can assign probabilities to *p*, *b* and many other shapes. For a question about *tape*, the reader needs the chance that the pictured mark agrees with each mark in the question. It also uses its best guess for what to display. The earlier code additionally computed a weighted mean of all possible character embeddings, which this decoder never consulted.

The new path stores one set of optical keys, maxima, normalizers, winners and display decisions per open page. A new question recomputes its own comparisons. The input photograph and the returned marks remain available even if the proposed spelling is wrong. No inferred answer becomes an optical label for a later question.

## Replay

| CPU reader | Same responses | Errors retained | Matching files | Answer packets | First 15 sequences (s) | Further 256 (s) | Peak extra bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 587/587 | 0 | 5,050/5,050 | 587 | 12.033 | 152.076 | 949,956 |
| Cited | 587/587 | 0 | 6,807/6,807 | 587 | 13.837 | 166.237 | 949,956 |

For each reader, the first fifteen sequences supply 75 questions in multiple formats. The next 256 supply 512 questions in four collections, including wrong pages and reversed requests. We used the [original release](../direct-reader/) as the reference, including its failures. A match requires the normalized decision record with scores, selections and history flags, and every digest of a returned file. Reply time and evidence time were excluded. The first cold query and a separate probe with an unnamed sign are additional checks. Peak bytes count only the extra tensors kept for subsequent questions. The fitted network is unchanged.

## A paired clock on original photographs

| Method | First question (s) | Follow-up (s) | Both (s) | Pass 1 (s) | Pass 2 (s) | Median follow-up (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full mean | 29.774 | 28.552 | 58.326 | 29.273 | 29.053 | 1705.289 |
| Rescaled mean | 8.148 | 6.655 | 14.803 | 7.124 | 7.679 | 467.379 |
| No mean | 7.120 | 5.569 | 12.688 | 6.436 | 6.253 | 365.266 |
| No mean, page terms retained | 7.118 | 3.174 | 10.292 | 5.191 | 5.101 | 194.696 |

The same Cited weights answered two questions for each of eight pictured pages, one original case in each of four collections in two typefaces. Both the question and passage were pictures. Each method read the 16 requests twice on one CPU core, rotating the order of methods and reversing it on the second pass. The first question includes preparing the page. Each timing includes creating and hashing the reply in memory. Weight loading, disk writes and accuracy scoring are outside. The [rescaling comparison](../optical-scale/) had kept the unused vector.

Dropping the unused mean accounted for most of the improvement, from 58.33 to 12.69 seconds. Keeping the page’s optical evidence between questions brought this to 10.29 seconds, or 5.67 times the original rate. The first readings took 7.12 seconds in both versions without the mean. The follow-ups took 3.17 seconds with retained evidence versus 5.57 seconds with recomputation.

The shared page passed all [eligibility checks](result.json), including the separate comparison against the faster rescaled mean. These results support retaining the camera state when a reader opens a page for repeated questions. The optical evidence is private to that open page. A new page starts from its own pixels.

The clock describes eight repeated inputs. Accuracy on a fresh page remains a separate question. The passages and return files stay local. [English run](english.json) · [Cited run](cited.json) · [Recount code](../../../research/mark_sheet/check.py)
