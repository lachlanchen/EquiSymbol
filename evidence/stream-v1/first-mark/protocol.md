# Does the first visible mark help a longer answer?

The [visual writer](../continuing-ink/) matched two of 184 test questions whose references require more than a contiguous sequence of normalized words. It could also follow a good quotation beyond the end of the answer. Can language pretraining help it write more flexibly while keeping a useful role for the native visual model?

## Interface

Reuse the original English case images and the native reader's anonymous glyphs. Read both source and question through Lines, record the proposed visual stream, retain physical offsets and preserve the original. Apply the same interface to a typed or anonymous stream. No original transcript can substitute for a failed reading. Inputs to the auxiliary language body consist of the proposed glyphs' available spellings, with an object replacement symbol for an unrecognized glyph. Preserve unknown crops separately. The compact writer can still address marks by their shape on the original page.

Use the local [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) snapshot, revision 89644892e4d85e24eaac8bacfd4f463576704203. Use its language part. The native model supplies the visual analysis, including the distribution of the next drawing from the question and page. Fit [low-rank updates](https://arxiv.org/abs/2106.09685) to the last language blocks to make a comparison with a model adapted to short story answers. The native camera, Root and Continue stay frozen. Report trained and resident counts separately.

A language action proposes a short strip. Keep one stop action and tokens whose decoded bytes give a nonempty string of marks in the pre-existing visual writer alphabet. Compile each admitted action as an array of glyph addresses. Emit those marks before decoding the answer packet. The language proposal acts on standard print. It cannot invent an unsupported ancient character. This experiment does not test a new handwriting generator.

## Two timescales

At a common visible prefix, group language proposals by first mark. Distinguish stop, a nonspace onset, and the first nonspace mark following a single initial space. Only those events receive native guidance. A space-only or double-space prefix receives no direct guidance. Compute the distribution of the native onset by a one-step continuation through a space, retaining all compatible source positions. Lift each supported onset mass back through the language model's conditional choice of a whole strip. Return the remaining mass through the unmodified strip distribution. The method combines spatial evidence with a language prior. It does not reconstruct all paths under two different tokenizers. Related work addresses [sampling bytes](https://arxiv.org/abs/2506.14123), [transfer through byte predictions](https://arxiv.org/abs/2604.07466) and [prefix marginalization](https://arxiv.org/abs/2607.22334).

Start the adapted language model and the visually weighted law with equal probability for a whole answer. Update the odds by each model's likelihood of the strip just written. Both models see the mixed model's actual history. This gives a bound in log loss against either law, including on answers with many steps. It does not guarantee a better greedy reply. No benchmark-derived blending coefficient, answer selection, task identifier or acceptance rewrite is permitted.

## Test

Retain both full collections, 920 validation and 919 test questions on 23 stories each. These are repeated benchmarks. The earlier answers and aggregate scores shaped this question. No untouched-test claim is possible. Preserve the [old decision](../continuing-ink/check.json) and the [additional composition analysis](../continuing-ink/pieces.json). Fit on the authenticated 6,395 FairytaleQA training cases, excluding the 48 historical stories and overlaps as before. No new data from held questions, reference answers or decisions enters training. The compact writer had additional CoQA training. Pretraining exposure in the larger model is unknown.

Record before the first fit the complete prompt, code, learning schedule, precision and numerical checks. Restore the terminal fit only. Freeze the following together on all enrolled screen cases.

* The original language body without adaptation, on the native reader's proposed glyphs.
* The adapted language body on those same glyphs.
* The visual redistribution alone, using the adapted body's within-group choices.
* The whole-answer mixture.
* The mixture on the original displaced story with the same question.
* The mixture on clean typed input after visual encoding.
* The adapted language body on the displaced story, as a control for the application choice.

Use the original Root and Continue scores as additional controls, checking identical source and question proposals. Count blank, unreadable, uncompleted and failed requests as zero. Release costs and actual coverage, normalized exact, literal equality and the earlier exploratory extension counts. Report word F1 under the [same rule](../continuing-ink/protocol.md) with paired whole-story intervals from 10,000 PCG64(30270144) resamples, separately in each split. Repeat after excluding the previously studied optical questions. Report the stricter subset with every reference at least three normalized words and unavailable as one run in the prompt or a training answer. Report how often visual coupling changes the adapted output. Group transfer cannot be credited for gains shared with the adapted language control.

Require on **both** splits at least 95% readable completion, fully checked output packets and positive lower F1 limits against Root, Continue and the displaced page to qualify an optional story application. For the mixture also require a lower limit above −1 point against the adapted language body on each split. An advantage for visual coupling requires both lower limits against the adapted language body above zero. If the mixture misses its gate, evaluate the same application criteria for the adapted body, using its corresponding displaced pass. Otherwise keep the earlier reader. Any application retains explicit recognition and source checks. Replacing the general conversation or independent quotation reader is outside the scope of this trial.

One CPU core and at most one 4090 D per stage. Bound GPU work at 16 GiB host, 23 GiB allocated on device and four hours per stage. CPU work may use 10 GiB and two hours per stage. Disable process swap, use at most 12 GiB added storage and reuse local weights, marks, images and corpora. Keep private texts, model outputs and intermediate training materials local. No deployment on the original score panel alone without a separate end-to-end check.
