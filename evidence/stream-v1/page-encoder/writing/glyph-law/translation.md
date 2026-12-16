# A smaller visual vocabulary head helped translation into Chinese

A writer can select a picture for its next mark without feeding a text label into its next step. The [shared readout](design.md) scores a group and then its members. It uses one rule for the relative probabilities within all groups. It cannot set all 255 log probability ratios in a full group independently. This constraint costs some accuracy but lets the readout use 193,440 learned parameters where a separate score for each drawing uses 9,658,624.

The comparison continues the same visual model on 8,396,580 training presentations per fit. Each fit used the same 45,147 updates, 634,132,504 supervised decisions and 564,935,430 drawing targets. The original writer with projected feedback supplies the starting point, Address. Repeat continues training with the original pen. Dense and Shared replace the pen and feed back the chosen picture. Changing the factorization also changes the capacity and learning problem. The [design](design.md) and [evaluation](evaluation.md) preceded the outputs.

## Translation

Each cell gives the mean of the stopped, per-sentence character score on 512 requests. A reply that runs out of steps contributes zero. The directions share source pairs. The last columns count valid endings and exact translations over all 2,048 requests.

| Writer | OPUS to English | OPUS to Chinese | FLORES to English | FLORES to Chinese | Mean | Ended | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Address | .3767 | .1669 | .3297 | .1098 | .2458 | 1,827 | 5 |
| Repeat | .4087 | .1817 | .3432 | .1107 | .2611 | 1,858 | 8 |
| Dense | .4088 | .2706 | .3545 | .2121 | .3115 | 1,916 | 14 |
| Shared | .4023 | .2646 | .3539 | .1978 | .3047 | 1,907 | 11 |
| Text assistant | .5431 | .2917 | .5210 | .2425 | .3996 | 2,039 | 24 |

The [text model](../feedback/external/) was trained separately and uses different units of generation. The original [five sets of responses](translations/freeze.json) were signed together before any scoring. The [results](translations/result.json) contain 10,000 paired draws of the sentence pairs within corpus. The 95% intervals describe variation across pairs, conditional on one fit per condition.

Shared gained 0.0589 [0.0523, 0.0657] over Address and 0.0436 [0.0378, 0.0493] over Repeat. Chinese accounted for most of the latter gain. On OPUS the improvement was 0.0829 [0.0715, 0.0950] and on FLORES it was 0.0871 [0.0797, 0.0946]. The corresponding English estimates were −0.0065 [−0.0201, 0.0066] and 0.0108 [−0.0021, 0.0237].

Shared fell 0.0069 [0.0020, 0.0117] short of Dense, within the prespecified mean tolerance of 0.02. It fell 0.0949 [0.0879, 0.1019] short of the text assistant. None of the five systems returned an exact FLORES sentence. Character agreement does not establish that the meaning is right.

**Both new visual writers failed the stopping requirement.** Each needed 461 valid endings in every group. Shared produced 449 and 443 in English and 510 and 505 in Chinese. Dense produced 457 and 442 in English and 509 and 508 in Chinese. At the 192-decision limit, 41 of the 132 capped English replies from Shared ended with three identical runs of four or more cells. So did all nine capped Chinese replies. A [separate length experiment](length/protocol.md) checks these cases without revising the original grades.

Ambiguous printed forms also matter. The learned interpreter gave Shared its 0.3047. A literal inverse that left every ambiguous drawing unresolved gave 0.1749. Shared still exceeded Repeat’s literal 0.1386. The task measures the reading convention as well as the emitted pictures.

## One RTX 4090 D

| Writer | Writer weights | Fit seconds | Peak allocated GiB | Fit board MJ | Translation seconds | Translation board kJ |
|---|---:|---:|---:|---:|---:|---:|
| [Repeat](repeat/fit.json) | 54,752,710 | 4,833.4 | 6.90 | 1.426 | 62.2 | 8.01 |
| [Dense](dense/fit.json) | 64,148,422 | 5,829.8 | 7.72 | 1.724 | 57.2 | 7.39 |
| [Shared](shared/fit.json) | 54,683,238 | 5,084.4 | 6.89 | 1.497 | 59.9 | 7.55 |

The pen shrank by a factor of 49.93, the whole writer by 14.8%. Add 908,352 camera weights and, when reading the output as text, another 460,117 interpreter weights. Repeat also uses this interpreter during its own generation. All versions require the image bank and rendering assets. Shared saved 12.8% of Dense's measured training time and 13.2% of board energy. Repeat cost less to train. For the same requests, Dense finished [generation](translations/dense.json) before [Shared](translations/shared.json). Wall times are single observations. The script times the translation loop including serialization. The whole-board counters start before model restore and include other board activity. Neither measurement includes scoring.
