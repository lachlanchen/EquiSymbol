# A temporary alphabet for a quotation

An unfamiliar sign can occur in a question, in a passage and in the answer. A reader can use these occurrences together before it knows the name of the sign. In 246 questions on printed Traditional Chinese passages, a writer with an 8,286-mark vocabulary got **109** answers exactly right with an unknown-symbol barrier. Giving the unknown shapes distinct temporary addresses and learning how to use those addresses raised the count to **152**. The reader with a larger permanent alphabet got **182**. We retain the larger alphabet.

[Comparison plan](protocol.md) · [Training design](training.md) · [Mathematics and Lean](geometry.md) · [Complete results](result.json) · [Independent recount](check.json)

## What the writer can see

The input consists of two paired streams, one for the page and one for the question. Each position keeps the observed crop and its proposed reading. The writer sees addresses for the proposed readings. At the first appearance of an unnamed form it assigns the next temporary address. Repetition requires equal dimensions and pixel values in all four channels. Up to 128 forms can be kept per request. Word merges stop at each unnamed form. Its address is an ordinary competitor at the output and takes one step. At a stop, the entire response must identify a continuous stretch of the page. We keep the proposed signs and the original crop sequence separately. Several occurrences may have the same reading.

The vision system has already chosen the boundaries of each sign. In this comparison the missing forms have known reference images in an extended alphabet held back from the writer. They can be read back for scoring. A sign with no such reference can still be displayed. **The reader has no information about the interior of an unnamed sign beyond exact visual equality.** A damaged second impression can receive a different address. No result measures the ability to name an unseen script.

## What was learned

We fixed the earlier [bilingual reading update](../answer-runs/fit.json), its [projected Qwen3-4B body](../answer-runs/) and the cameras. Using only original training requests, we hid classes of existing visual marks throughout the passage and question and taught the writer to recover the answer or decline. On roughly half the positive lessons a mark in the answer received priority for hiding. This used training labels. All test addresses come from missing images in the current vocabulary. The [course](course.json) contained 16,384 requests, including 9,180 with temporary symbols in the answer. Both fits took 3,782 updates on the same 146,269 decisions, of which 74,216 wrote temporary symbols.

* **Frozen** assigns the 128 vertices of a regular simplex to the temporary forms in order of appearance, with the same initial geometry on the input and output sides.
* **Shared** learns two centres, two log radii and one output bias, starting at Frozen. At a fixed hidden state it can change the overall mass on unnamed signs and the separation of their scores. The order among those signs stays fixed at that state. Changing the input centre and scale can change the subsequent hidden states.
* **Free** starts at the same rows and trains the input rows, output rows and biases separately.

| Fit | Trainable | Saved bytes | Fit s | Peak GiB | Board kWh | Correct temporary decisions during fit |
|---|---:|---:|---:|---:|---:|---:|
| shared | 5,123 | 1,331,508 | 1085.8 | 14.64 | 0.0909 | 65,906 |
| free | 655,488 | 2,622,096 | 1085.7 | 14.64 | 0.0912 | 64,438 |

The [Shared fit](shared.json) uses about one fitted scalar for every 128 in the Free layer. Its saved state includes 327,680 fixed scalars in the frame. This roughly halves the incremental file size. The whole transformer still runs and gradients traverse it to reach the input. The [Free fit](free.json) used essentially the same time and board energy on this RTX 4090 D. Energies cover the instrumented board intervals including restoration and checks. They omit CPU and host memory. Training counts accumulate during optimization.

## What changed on the original pictures

The first 1,910 requests use the 8,286-mark address set, with the 10,120-mark [expanded version](../full-script/) as Named. On the other 768 requests the [Parts camera](../letter-parts/) supplies letters. There the base set has 10,120 marks and Named has 10,320. We use both faces on 128 articles per language. Tests reuse previous views. They are held out from the two fits. Earlier results were known and upstream pretraining exposure is uncertain.

Affected means at least one unregistered image in either field. With none, the local writer inherits the identical barrier call. The table counts correct responses under each earlier scoring rule, including correct refusals on unanswerable items. For the four language comparisons at the top, all items are answerable. All exact answers in the three Latin-script groups also pass the location test.

| Panel | Requests | Affected | Barrier | Frozen | Shared | Free | Named |
|---|---:|---:|---:|---:|---:|---:|---:|
| Traditional Chinese | 246 | 246 | 109 | 119 | 152 | 163 | 182 |
| Vietnamese | 256 | 256 | 40 | 26 | 35 | 41 | 53 |
| German | 256 | 62 | 88 | 88 | 88 | 88 | 91 |
| Spanish | 256 | 24 | 72 | 72 | 72 | 72 | 70 |
| Museum | 48 | 20 | 39 | 41 | 42 | 42 | 43 |
| Museum, exchanged | 48 | 20 | 0 | 0 | 0 | 0 | 0 |
| English | 256 | 0 | 216 | 216 | 216 | 216 | 216 |
| Simplified Chinese | 256 | 26 | 173 | 173 | 172 | 173 | 173 |
| English, rotated | 96 | 0 | 80 | 80 | 80 | 80 | 80 |
| Chinese, rotated | 96 | 22 | 65 | 65 | 65 | 65 | 65 |
| English support | 256 | 1 | 210 | 210 | 210 | 210 | 210 |
| Chinese support | 256 | 12 | 170 | 170 | 170 | 170 | 170 |
| External support | 256 | 16 | 146 | 146 | 147 | 146 | 146 |
| Chinese questions on English | 96 | 4 | 61 | 61 | 61 | 61 | 61 |

In the three support panels Shared answered 102, 66 and 29 of the 128 positive questions exactly and gave 20, 24 and 10 false answers in the respective 128 negative questions. The exchanged museum row scores against the original targets, so the 47 declines by Shared do not earn a match there.

On Traditional Chinese, 47 of 123 passages received both correct answers with Shared, compared with 27, 32, 56 and 69 for Barrier, Frozen, Free and Named. Shared returned a temporary sign in 110 replies. Only 51 of those answers were exact. The reader declined 13 times. The 152 exact answers also agree with the unnormalized reading sequences. On Vietnamese the same treatment gave 35 exact answers against 40 with barriers and 53 with the named letters. One Shared Vietnamese output reached the limit. Just three of its 94 replies containing temporary signs were exact.

### Paired differences

Each row compares Shared with the indicated alternative. Gains and losses count questions. Differences and 95% percentile intervals are in percentage points. Resample complete passages for Chinese or titles with both typefaces for the others, 10,000 paired PCG64 draws per panel with seed 30270509. The [record](result.json) also gives declines, natural answers, false answers on unanswerable items, raw string matches, F1 and local emission counts.

| Panel | Alternative | Gains | Losses | Difference | Interval |
|---|---|---:|---:|---:|---:|
| Traditional Chinese | barrier | 56 | 13 | 17.48 | 11.38 to 23.58 |
| Traditional Chinese | frozen | 40 | 7 | 13.41 | 8.13 to 19.11 |
| Traditional Chinese | free | 7 | 18 | −4.47 | −8.54 to −0.81 |
| Traditional Chinese | named | 8 | 38 | −12.20 | −17.48 to −6.91 |
| Vietnamese | barrier | 6 | 11 | −1.95 | −5.47 to 1.17 |
| Vietnamese | frozen | 11 | 2 | 3.52 | 0.78 to 6.64 |
| Vietnamese | free | 5 | 11 | −2.34 | −6.25 to 1.17 |
| Vietnamese | named | 2 | 20 | −7.03 | −11.72 to −3.13 |
| German | barrier | 0 | 0 | 0.00 | 0.00 to 0.00 |
| German | frozen | 0 | 0 | 0.00 | 0.00 to 0.00 |
| German | free | 0 | 0 | 0.00 | 0.00 to 0.00 |
| German | named | 0 | 3 | −1.17 | −3.13 to 0.00 |
| Spanish | barrier | 0 | 0 | 0.00 | 0.00 to 0.00 |
| Spanish | frozen | 0 | 0 | 0.00 | 0.00 to 0.00 |
| Spanish | free | 0 | 0 | 0.00 | 0.00 to 0.00 |
| Spanish | named | 2 | 0 | 0.78 | 0.00 to 1.95 |

Both learning contrasts were positive on the primary comparison. Shared missed the three-point noninferiority test against Free and the practical transfer test. The advantage of learning to quote a new form does not guarantee that sharing all those parameters is safe. We use the full available alphabet in ordinary reading and keep the temporary option experimental.

## Can the pictures be recovered?

The [input check](panel.json) found 367 affected requests in the first set and 342 in the second, with zero overflows. The [output check](reopen.json) verified all 2,247 distinct packets in the new archive and the original source addresses. In 64 [replacement tests](rename.json), the first 32 Shared requests in each set returning at least one local sign received new drawings with the same equality relations. All 64 repeated the same choices and locations. All 146 temporary output occurrences reproduced the replacements. These checks are conditional on the model having chosen an unnamed sign. The [independent calculation](check.json) reproduced 13,390 condition records and 124 intervals.

The source code for [addressing](../../../equisymbol/open_quote/), [learning](../../../research/open_quote/fit.py), [generation](../../../research/open_quote/emit.py) and [verification](../../../research/open_quote/check.py) is public. The receipts identify the private training and response records by digest. The two fitted local registers remain on the training machine. The reproducible evidence here consists of code, recorded costs and aggregate comparisons. The private page and answer bank is required for an exact corpus replay.
