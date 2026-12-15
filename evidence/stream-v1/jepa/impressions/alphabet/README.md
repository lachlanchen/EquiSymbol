# When the right picture is missing

The [reader](../) ranks example images. Expand its alphabet or remove an entry and the evidence changes underneath the same observer. We measured both effects under a [fixed protocol](protocol.md). The two decisions for this release are to keep full-precision keys and to require an explicit rejection policy before deriving another tape.

## Replacing the alphabet

We presented an unfamiliar rendering from one of two previously measured fonts to the same encoder. Its correct reference appeared once among 20,975 examples. The earlier comparison had 4,096. A separate key table sufficed to change the vocabulary. We kept the weights, images and their typeface fixed.

| Font | Queries | Earlier top one | Larger alphabet | Signed bytes | Changed winners |
|---|---:|---:|---:|---:|---:|
| Kaiti | 1,326 | 1,319 | 1,296 | 1,297 | 1 |
| Jason Handwriting 6 | 1,549 | 1,395 | 1,207 | 1,210 | 20 |

The additional candidates included 14,831 identities from training. All query identities remained outside training. For Jason, 10 choices improved with byte keys and seven worsened. Three switched between wrong answers. That gives 98.71% agreement on the winning address, below the registered 99%. On Kaiti the only change helped. Long Cang, reserved for calibration with 675 queries, had seven changes, three losses and no gains on the expanded alphabet.

Byte keys reduced the vector table from 10,739,200 to 2,684,800 bytes. The 20,975 original 64 by 64 RGBA images still occupy 343,654,400 bytes uncompressed. There is also an availability mask, address metadata and the 1,243,520-byte checkpoint. Index construction in the recorded one-core pass took 7.99 seconds for float and 9.39 seconds for bytes. All Kaiti queries took 0.76 and 0.59 seconds respectively. All Jason queries took 1.08 and 0.78 seconds. These single observations include measurement and scoring against an existing index. They exclude rendering the inputs and recovering the original pictures.

## Deciding to leave the ink alone

We deleted 5,181 references by a fixed hash. A missing target now had 15,794 wrong alternatives. We used only the 171 omitted Long Cang queries to calibrate separate upper tails of the leading score and its margin over the next address. The cutoffs for the **byte** reader were 0.83533 and 0.09994. The table records correct substitutions among all present queries and mistaken substitutions among all missing queries.

| Rule | Kaiti present | Kaiti missing | Jason present | Jason missing |
|---|---:|---:|---:|---:|
| Always suggest | 1,013 / 1,032 | 294 / 294 | 962 / 1,180 | 369 / 369 |
| Score only | 864 | 30 | 272 | 8 |
| Margin only | 703 | 29 | 406 | 20 |
| Require both | 637 | 14 | 192 | 6 |

With both checks, 637 of 637 substitutions among present Kaiti targets were right and 192 of 193 among present Jason targets were right. The false acceptance rates on missing targets were 4.76% (95% Wilson interval 2.9–7.8%) and 1.63% (0.7–3.5%). Jason correct coverage was only 16.27% (14.3–18.5%). The proposed threshold therefore fails the coverage requirement. In the absence of exchangeability the [mathematical limit](limits.md) cannot travel with the font.

The [probe](../../../../../research/probe_ilm_alphabet.py) verified both source locations and their full RGBA payloads throughout. A refusal returned the original observation. The [second implementation](../../../../../research/verify_ilm_alphabet.py) recovered all best and second addresses, score differences and cutoff decisions by an independent product calculation. See the [complete results](result.json) and [verification](verification.json). These are measurements on previously tested font queries with new reference sets. They are separate from the handwritten study.
