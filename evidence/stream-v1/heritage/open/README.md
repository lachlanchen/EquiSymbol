# Reading by example without assigning a code

Give the reader several drawings of an unfamiliar sign. It can match another drawing to an example, and the original image remains in the answer record. No Unicode value, pronunciation or title is needed to add an example. The reader matched **2,153 of 2,648** query images in small vocabularies that contained the right sign. It made more mistakes than the previous reader across the full catalogue.

[Plan](plan.md) · [Method](protocol.md) · [Development choice](choice.json) · [Scores](result.json) · [Checks](recount.json) · [Missing signs](absence/) · [Packed directions](direction.md)

## How many examples make a difference?

From 12,480 catalogued characters with historical examples, [withhold 2,477](selection.json) and their 50,707 historical training drawings from representation learning. Of these, **626 characters** had distinct query drawings in the test partition. Each new identity has one to five images when enrolled at the higher budget. The input is a new image of the same identity. The primary comparison varies how many candidates are offered. Even a perfect local match only identifies an example group. It gives no evidence about the sign's original meaning.

| Candidate set | One example | Up to five | Change in correct answers, 95% interval in percentage points |
| --- | ---: | ---: | ---: |
| Local set of 22, 23 or 32 positions | 1,405 | 2,153 | +28.25 [24.29, 32.47] |
| All 2,477 additions | 789 | 1,482 | +26.17 [22.26, 29.74] |
| All 12,480, including existing signs | 466 | 983 | +19.52 [16.24, 22.95] |

All denominators are 2,648. In the local five-example comparison, nearest foreground Dice overlap got 1,106 correct. The trained reader gained 1,113 answers and lost 66 against Dice. The difference was 39.54 percentage points [36.58, 42.34]. With a different sign presented as the query, it returned the originally sought position in 22 cases. When all supplied examples came from another collection, it got 115 of 146 local matches right. The intervals use 10,000 draws of whole identities. Repeated use of these collections, identical underlying inscriptions in different sources and similarities between hands limit the generalization claim.

At the development cutoff the reader returned 2,181 matches, including 2,000 correct (91.7%). Coverage was 82.4%. In the full bank, 1,406 queries were assigned to a previously trained class. Adding the new groups also displaced 135 correct old assignments. The [missing-sign comparison](absence/) tests a risk the closed comparison cannot reveal. An unrelated set of alternatives can give a wrong candidate nearly all the relative probability.

## What did the extra training objective buy?

Both models began with identical weights. Each saw 18,874,368 presentations of historical drawings over 49,152 updates on one RTX 4090 D. The [ordinary objective](ordinary.json) trained identity and writing-system classifiers. The [second objective](paired.json) also rewarded agreement between two views of a sign. The ordinary model won the development comparison across all labels, 1,024 to 1,001, so all main results use that model. On test the paired objective gave 942 against 983 correct across all labels, a difference of −1.55 points [−3.46, 0.41]. For local matching the direction reversed, 2,228 against 2,153, +2.83 points [1.37, 4.43]. This secondary result motivates a separate local study.

Each retained reader has 1,387,433 learned parameters. A local example direction uses 48 bytes in addition to the retained image, its length and the common model. [Packing](direction.md) changed 123 first choices compared with the full-precision directions, with 20 gains and 33 losses. The resulting 2,153 correct matches compare with 2,166 in full precision.

The [multiple-centre comparison](variants/) improves the forced reading to 10,484 of 13,701. A [follow-up on unrecognised signs](variants/support/) keeps the same ranking and withholds more labels on rare characters.

## Where a new reader falls short

A [third fit](all.json) used every available training identity. It took 515 seconds and 1.54 GB peak allocated device memory. The [compiled index](serving.json) uses 599,040 bytes of directions and 49,920 bytes of article addresses. The articles themselves occupy 13,303,224 compressed bytes. The 5,577,180-byte neural weights are separate.

| Test images | New reader | [Earlier reader](../) |
| --- | ---: | ---: |
| Hanziyuan | 1,727 / 2,514 | 1,711 / 2,514 |
| OBIMD | 1,702 / 1,967 | 1,741 / 1,967 |
| EVOBC | 6,570 / 9,220 | 6,802 / 9,220 |
| Combined | 9,999 / 13,701 | 10,254 / 13,701 |

The difference was −1.86 points [−2.55, −1.15]. Of 8,059 accepted readings, 7,643 were right. The reader accepted 53 of 272 drawings whose identity had no historical training example. The previous [selective reader](../selective/) accepted six of those 272. It remains the default for single signs. Restoring full-precision directions alone gave 10,029 correct. A separate diagnostic scoring the temporary training classifier gave 10,343. The training classifier includes extra modern names. It was never used as the reader in the comparison.

The first independent check expected the historical ledger to end immediately after the drawings. It stopped on the additional page and typography controls. The [corrected check](../../../../research/audit_stream_open_sign.py) verifies every historical row, then checks the counts and decisions of all five extra groups against the existing report. The model, threshold and original observations stayed fixed.

These comparisons use the [Hanziyuan](https://hanziyuan.net/) collection, OBIMD and [EVOBC](https://arxiv.org/abs/2401.12467). The underlying drawings, sample banks, row-level records and weights remain on the research workstation. See the [source inventory](../inventory.json) for scope and exclusions.

## Running an example vocabulary locally

The [CPU replay](runtime.json) created 78 portable example files from 7,040 supplied drawings, restored them and queried each of 2,648 images separately. All local directions, first choices and acceptance decisions matched the batched results. The 78 files occupied 1,401,179 bytes together, including 118,896 bytes of directions. The median warm time was 4.31 ms for an example match. In a separate replay of all 13,701 catalogue queries, the median was 8.54 ms. Every first choice and decision matched the batch. The two command-line replays of the first local case produced identical reports.

Use this on a workstation with the fitted weights. Each `--sign` adds one position. A second picture following the same flag gives a second example of that position.

```bash
release=eb8a5174d545ce5a1012d03dc80df3e6323dcc32e2b3bd0aa9ff2efba0e32ce4
python -m radial.stream_example_bank --release "$release" \
  --sign first.png variant.png --sign second.png --query scan.png --out reading
python -m radial.stream_example_bank --release "$release" \
  --bank reading/vocabulary.eqb --query new-scan.png --out another
```

The [original reader](../../../../radial/stream_example_bank.py) assumes the set contains an answer. Reuse its saved bank with the [additional outcome](absence/) when this assumption is doubtful. Keep the original .eqg stream with any interpretation.
