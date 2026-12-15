# What changed across the four fits

Each run continued the same 247,220-parameter [Predict reader](../predict.json). The 16 passes saw 51,777,376 positions, including 5,772,769 covered nonspace positions, in identical batches. The observed label order and the random-number generator states matched across every epoch. Each terminal model occupies 1,001,880 bytes. Auxiliary information stays on the training side.

| Continuation | New lines per four visits | Visual targets | Updates | Seconds | Allocated GiB, peak | Board kJ |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [Repeat](repeat.json) | 0 | — | 13,200 | 144.43 | 2.866 | 28.872 |
| [Print](fits/print.json) | 3 | — | 13,200 | 150.81 | 5.224 | 29.701 |
| [Context](fits/context.json) | 3 | Matched occurrence | 13,200 | 157.88 | 8.406 | 31.146 |
| [Rotate](fits/rotate.json) | 3 | Other occurrences allowed | 13,200 | 168.68 | 8.442 | 32.171 |

The fits ran serially on the same RTX 4090 D, with one CPU core and zero swap. Times include reading and checking the input material. Energy uses the whole board counter between admission and final serialization, including other board activity and excluding host energy. These are individual training runs. Their timing cannot predict the cost on a different machine.

## Input control

We [reprinted](print.json) the original 184,800 training lines. A new print was possible for 184,794 lines. We kept the original in the remaining six cases. The resulting centre or width arrays changed for 184,386 lines. For each new line, the ordinal at each physical centre carried the same supervisory label as its counterpart.

The [second set of Chromium captures](browser.json) contains 2,048 unique images, two per question. The Ming setting rendered 103,922 sites in AR PL UMing CN, 18 in Noto Sans CJK SC and four in HanaMinB. The other setting used Ubuntu Mono for 77,921, AR PL SungtiL GB for 25,605, Noto Sans CJK SC for 414 and HanaMinB for four. Neither Ubuntu Mono nor AR PL SungtiL GB occurred in the new paired press. Browser family names identify settings, with fallback fonts recorded for each request.

All 1,024 requests remained distinct after case folding and whitespace removal. None occurred intact within any individual line used to train this reader. Of these, 894 were already longer than the 48-position capacity. This check does not exclude exposure to fragments, the same title, the same documents elsewhere or related examples in the question selector. See the [typed control](canonical.json).

## Occurrence control

The reference is a 96-component feature at the actual centre on the unaugmented original line. We independently built the table twice with the frozen parent. The two 3,406,233,600-byte tensors had the same digest. Both Context and Rotate align the student's corresponding local feature with this target by mean cosine distance. Hidden and visible nonspace means each have a coefficient of one quarter in the total loss. The ordinary supervised objective still supplies most terms.

An [independent reconstruction](checks.json) formed 6,578 identity groups from 2,885,942 nonspace occurrences. Of these groups 1,201 were singletons. In 16 passes the within-group rotation left 101,694 of 46,175,072 addresses unchanged (0.220%). Every pass used each target once. It preserved every group label. The [expectation calculation](conditional.md) gives the specific claim tested by this control.

## Execution details

The [protocol](protocol.md) predates collection. Two starts failed before the first training step. For Repeat, an additional device reservation conflicted with the trainer's own reservation. Removing the duplicate let the trainer reserve the card. For Print, the proposed report name belonged to the input manifest. A separate output directory for Print, Context and Rotate preserved that manifest. The same training function ran in all four cases. Both failures occurred before the optimizer existed. The inputs, resolution, optimizer settings and evaluation rules remained fixed.
