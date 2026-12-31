# Using the reader for correspondence, instructions and documents

Use **8B** by default on the 24 GB workstation. On 95 prompts from IFEval, 76 responses stopped and met every instruction, up from 58 with 2B. Both systems preserved 19 of 21 page answers and met every recorded requirement on eight of twelve office threads. The advantage in instruction following came with a higher memory cost and longer waits for some replies.

[Open the app](../../../docs/daily.md) · [Plan](protocol.md) · [Questions](inputs.json) · [2B](2b.json) · [8B](8b.json) · [Answers and marks](result.json) · [Recount](check.json) · [Browser](browser.json) · [Terminal](client.json)

## What was measured

Chat uses one local [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) or [8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) companion. In the same application Lines can answer a question by reading the marks on a page. Quick read uses Lines on framed streams. On photographs [the learned decision](../ink-choice/) chooses the reader first. A general reply passes through the same anonymous glyph encoder as a typed message. Strings are reconstructed from the displayed cells. These scores describe a working combination. They do not demonstrate that a small reader learned how to chat from the message tests.

| Companion | Strict /95 | Loose /95 | Limit | Strict and stopped /95 | Individual strict rules | Whole threads /12 | Pages /21 | Lines only /12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B | 73 | 75 | 24 | 58 | 117/146 | 8 | 19 | 10 |
| 8B | 84 | 84 | 15 | 76 | 133/146 | 8 | 19 | 10 |

We used the original strict and loose checkers on [IFEval](https://arxiv.org/abs/2311.07911). We left out 64 earlier cases, ranked the remaining distinct prompts by the registered hash and screened the first 96. One promotional health claim was excluded before generation. Both systems saw the other 95 intact with a maximum of 768 new pieces per response. Require a natural stop for the main score. With the larger companion 20 prompts gained and 2 lost this credit. The change was 18.95 percentage points with a 95% interval from 10.53 to 27.37 (10,000 paired prompt resamples). The tests check compliance with specified instructions. They do not establish factual accuracy. Neither model's pretraining exposure is known.

The twelve [workplace examples](../../../research/day/tasks.py) require two answers each. The first model answer became context for the follow-up. Both turns must stop and satisfy their original inclusion, exclusion and formatting checks. This constructed exercise measures details such as a changed pickup time and a reference number. It does not assess writing quality or entailment. The 21 earlier page checks and the forced Lines comparison are integration replays.

The 8B writer gave **49** when a revised purchase cost 51. It moved 15:35 back ten minutes to 14:55, missing 15:25. On the room rental it found the correct amount but printed a calculation where only the number was requested. Its Chinese review reminder preserved the deadline and order number while dropping the recipient's name. The last case fails a stricter requirement than the literal request to address that person. A name check cannot by itself measure whether a reminder is useful. The compact model also missed two format requirements and mistranslated a shuttle as a flight. Use these replies as drafts and verify the facts.

## The cost of a request

| Companion | Restore s | Peak GPU GiB | First output s | Instructions s | Instruction p95 s | Office s | Quick read s | Lines s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B | 15.9 | 4.88 | 0.02 | 3.60 | 9.51 | 0.32 | 0.04 | 0.02 |
| 8B | 53.9 | 17.56 | 0.03 | 6.04 | 17.55 | 0.46 | 0.05 | 0.03 |

One RTX 4090 D at a time with one CPU core. Restore includes file checks and excludes process launch. Peak is the maximum allocated by PyTorch. The first-output column times the first generated piece on instructions. The remaining request times include preparing the visible answer. All except p95 are medians. Input and output lengths vary. The two page columns cover different subsets, and these single passes do not determine a causal speed ratio.

The installed 8B application then returned [17 replies in Chrome](browser.json) at two viewport sizes. Both sessions completed two turns in the current language, recovered after an invalid request and a cancelled reply, kept a separate tab empty and opened the second page of a PDF. Downloaded answers retained their PNG and EQG bytes. On an English screenshot the Hands camera returned 558 proposed marks. The inspector reproduced every original cut, a click selected its associated mark and both the proposal and the reviewed spelling gave the original Lines answer. [Seven command-line calls](client.json) recovered the checked results from outside the repository, including the imperfect formatting in the room rental. The tests used a narrow browser window for phone layout and ran on the workstation. The source documents and IFEval answers stay outside this release.
