# A bilingual decoder after instruction training

We retained the **79,524,480-parameter** language model without the extra source-address head. The larger model gave slightly lower losses. The gap fell inside the margin set in the [selection rule](../assistant-selection.md). The chosen checkpoint is the base for free answers, compression, image-conditioned writing and comparison with a pretrained partner. All three native fits ran without the partner.

The [corpus stage](../pretrain/replay.json) trained the language backbone on 11,811,160,064 next-token targets. The [adaptation stage](../adaptation-plan.md) drew from [7,250,251 episodes](../chat/README.md), with general text rehearsal. A common fit preceded two continuations. Each continuation saw the same packs and started from the same terminal parent. Counts include repeated exposures. The matched comparison costs an extra branch.

| Run | Updates | Nonpadding positions | Supervised targets | Wall s | Both boards, kWh |
|---|---:|---:|---:|---:|---:|
| [Common fit](../chat/shared.json) | 25,131 | 1,626,187,868 | 845,082,011 | 7,139 | 1.161 |
| [Ordinary](../chat/ordinary.json) | 8,546 | 553,804,366 | 214,587,917 | 2,448 | 0.395 |
| [Source address](../chat/address.json) | 8,546 | 553,804,366 | 214,587,917 | 2,458 | 0.398 |

The runs used two RTX 4090 D cards and at most 8.47 GiB of allocator live storage per worker. Each energy estimate is the difference between the two boards’ cumulative readings at the recorded endpoints, summed over devices. Other work on a board contributes. The estimates exclude the host. All three runs exited with status zero and used no swap in their cgroups.

| Native model | Assistant | General language | Selection score |
|---|---:|---:|---:|
| Common fit | 0.851252 | 2.473916 | 1.098643 |
| Ordinary | 0.848245 | 2.456156 | 1.093861 |
| Source address | **0.845628** | 2.456158 | **1.091244** |

The first two quantities are equal-source means of development loss in nats per supervised token across eleven request collections and thirteen general collections. The [decision](../chat/decision.json) adds one tenth of the second mean to the first. All three candidates passed the regression checks. Ordinary scored 0.002617 above the minimum, within the fixed 0.003 tolerance. The common fit lay outside it.

The new head costs 82,561 parameters. Disabling it at inference raises its model’s assistant loss to 0.847925. Both continuations lose ground against their parent on passage spans and the small collection of real image transcriptions. A lower mean here can coexist with wrong free answers. [Choice](../exams/choices.md) and [generation](../exams/open.md) tests examine that difference.

The [float release](model.json) needs 318,238,720 bytes of language weights and [its eight-bit counterpart](int8.json) needs 80,799,224. Adding the shared optical assets brings the [recorded totals](package.json) to 354,347,216 and 116,907,720 bytes. The packing changes storage precision. The [compact comparison](../portable/) tests both width and precision. An attached library, specialist networks and any pretrained partner incur additional costs. The weights and private records stay on the research workstation.
