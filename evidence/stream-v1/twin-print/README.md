# Two print layouts and a shared next mark

[Registered test](protocol.md) · [Update rule](method.md) · [First-step correction](precision.md) · [Geometric limit](theory.md) · [Lean check](proof.json) · [Spacing comparison](../spacing-transfer/)

Learning from the two layouts changed the answers but failed to recover a single exact response on square cells. We kept Plane as the comparator for further work. The follow-up changes the white gaps at the input.

## Same history, different paper

An answer can have several possible next actions whose printed beginnings look identical. We grouped the entire legal output vocabulary by first physical edge, including separate boundary events. The 151,645 actions occupied 17,935 groups. The largest group contained 53,021 actions. The computed loss agreed with a separate reduction within 0.00000046 and the [gradient check](trial.json) found zero differing components out of 81,920. An earlier preflight incorrectly required an immediately visible change after BF16 rounding. Both conditions used the [same corrected test](precision.md) before training.

The two conditions share the 26-block frozen prefix of the same visual language model. Each starts with the same [Plane](../reading-rotation/) weights and learns its own 81,920 gains at the remaining ten blocks. Mean learns the two answer likelihoods. Affinity also penalises disagreement in first-edge mass at identical target histories. In both cases the actual decoder sees **one layout**, writes its own answer and uses its own emitted ink for feedback.

We validated the source addresses against the CMRC annotations. Screening 4,044 pairs yielded 748 eligible articles, including 96 articles reserved before adaptation. We removed long shared passages from the remaining set and fitted on 649 articles. Each has two questions and two printings. See [selection](pairs.json), [page construction](data.json) and [the full fit](fit.json). These are public training questions reserved within this study. They are unsuitable as proof of no prior exposure. The original development, trial and DRCD test material were excluded from fitting.

## Strict answers

The first four measures are exact stopped visible answers within both budgets, after deleting whitespace. Square and proportional each count 192 questions. Both counts the same question answered correctly twice. Four requires a complete article, both questions in both layouts. The early pilot counts the same 32 questions in each layout. News measures 32 reports with two questions before and after exchanging two passages of text.

| Reader | Square | Proportional | Both | Four | Pilot square | Pilot proportional | News |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plane | 0 | 64 | 0 | 0 | 0 | 8 | 19 |
| Mean | 0 | 70 | 0 | 0 | 0 | 9 | 15 |
| Affinity | 0 | 56 | 0 | 0 | 0 | 8 | 12 |

The [registered complete-article comparison](result.json) failed. Every paired 97.5% interval collapsed to [0, 0] because there were no complete articles in any condition. The 384 reserved output packets differed on 164 requests between Affinity and Mean. All three readers wrote legible marks on all 192 square-cell questions, yet none gave the exact answer. Plane stopped on all 192. Mean and Affinity stopped on 179 and 174. Neither improved the complete-article count. Mean gained six proportional answers and Affinity lost eight relative to Plane.

All three preserved six of the eight previous proportional successes and neither of the two square successes. The proportional pilot had two double successes on Plane and one each on Mean and Affinity. The two learned readers also fell below the earlier news threshold of 16 reports. The QA prerequisite failed for both. No continuation result is inferred.

## Cost and audit

Two passes for each fit covered 5,192 pictured requests and 73,008 answer positions per condition. The frozen prefix computation was shared. Across the 326 paired updates Affinity lowered the average disagreement term from 1.022 to 0.662 over the two training runs. Its mean answer cost was higher, 1.929 versus 1.832 nats. Joint fitting took 1,395.6 s on one RTX 4090 D with 17.34 GiB peak allocated and 408.6 kJ measured at the whole board. Inference still uses the complete 8B body.

The 960 replies per reader took [278.9 s on Plane](write-plane.json), [342.5 s on Mean](write-mean.json) and [356.3 s on Affinity](write-affinity.json). We [closed 2,880 replies](sealed.json) with 59 caps. Plane matched the earlier 576 pilot and news replies. A [separate recount](recount.json) checked every response, three intervals and all 1,490 original publisher question addresses. Its first attempt expected an address record where the scorer had already extracted a string (private log SHA-256 `5a531cf03d825725084f9c968cd5c53aefcabeee2b01c1c700cd3fc44eaf210a`). The corrected checker reads the authenticated addresses separately and verifies their strings against that projection. The original grading output and predictions remain unchanged.

The page and answer images, publisher text, private fitted states and per-case ledgers remain local. This is a comparison of visual reading under changes of type. The pilot is a development diagnostic with previously used material. These experiments give no comparison against full pretraining costs and no automatic promotion to the general reader.
