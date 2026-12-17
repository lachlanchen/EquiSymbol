# Choosing between a picture and a word

[Protocol](protocol.md) · [Training data and original check](training.md) · [Training objective](theory.md) · [Direct](direct.json) · [Predict](predict.json) · [Readers](release.json) · [All outputs](freeze.json) · [Results](result.json)

A picture may be the answer to one question and a distraction for the next. Two students learned to point to drawings much more often than the original six-block model. **Neither retained enough word answers on the same layouts.** The original reader remains the default.

Predict found 513 of 640 drawing answers and 146 of 640 word answers. The original six-block reader with the same camera found 79 and 214. On 204 of the 640 word questions Predict returned the picture that answered the *other* question. On another 100 it selected an unrelated drawing. Those counts concern answers reduced to the indicated single mark. The detector had made the required drawing available on all 640 drawing requests.

Prediction of the displaced word representation helped over Direct on Chinese groups by 4.8 percentage points (95% interval 0.8 to 9.7). On English groups the corresponding difference was −1.0 points (−4.6 to 2.0). The comparison in both languages therefore fell short of the [specified test](protocol.md). The practical target is the right role for the question, including an answer entirely in ordinary text when the page contains pictures.

## Switching the medium of the answer

Eighty additional articles provided 49 English and 31 Chinese question pairs. Each pair appears in two prints. For a given print we first replace one answer with a drawing, leave the other in words and include a distraction. Then we exchange drawings. A success across the swap requires both questions to be correct on both placements. We repeat with the other answer replaced. A single error loses that group. Hence each article contributes four groups. The final column asks for every one of the 16 individual mixed answers on the article. English includes Wikipedia. The underlying ordinary prints have appeared in earlier evaluations. The mixed placements are new.

Language | Reader | All four | Both on one layout | Drawing | Words | Complete articles
---|---|---:|---:|---:|---:|---:
English | reference | 33/196 | 74/392 | 332/392 | 91/392 | 3/49
English | base | 15/196 | 32/392 | 58/392 | 169/392 | 0/49
English | direct | 42/196 | 100/392 | 328/392 | 118/392 | 4/49
English | predict | 40/196 | 97/392 | 319/392 | 124/392 | 3/49
Chinese | reference | 12/124 | 24/248 | 159/248 | 24/248 | 0/31
Chinese | base | 2/124 | 4/248 | 21/248 | 45/248 | 0/31
Chinese | direct | 4/124 | 8/248 | 189/248 | 16/248 | 0/31
Chinese | predict | 10/124 | 21/248 | 194/248 | 22/248 | 0/31

A correct answer needs the labeled page location as well as the right image or normalized spelling. A camera failure counts as an error. Reference has four blocks and a shorter training history. Base is the original six-block reader. Both use the same detector as the two new fits.

### Paired differences

The unit of resampling is the original article. Entries are percentage points on all four replies. Intervals use 10,000 paired bootstrap draws. Wins and losses count articles where one method won more groups than the other. An erased question has its original length but loses its visual features and word identities.

Language | Reader | Comparison | Difference | 95% interval | Wins | Losses
---|---|---|---:|---:|---:|---:
English | direct | base | +13.8 | +6.1 to +21.9 | 15 | 1
English | direct | reference | +4.6 | -1.0 to +11.2 | 8 | 6
English | direct | erased | +21.4 | +13.3 to +30.6 | 20 | 0
English | predict | base | +12.8 | +6.1 to +20.4 | 15 | 1
English | predict | reference | +3.6 | -1.5 to +8.7 | 9 | 5
English | predict | erased | +20.4 | +12.2 to +29.1 | 20 | 0
English | predict | direct | -1.0 | -4.6 to +2.0 | 3 | 4
Chinese | direct | base | +1.6 | -3.2 to +8.1 | 2 | 1
Chinese | direct | reference | -6.5 | -12.9 to -1.6 | 0 | 4
Chinese | direct | erased | +3.2 | 0.0 to +8.1 | 2 | 0
Chinese | predict | base | +6.5 | +0.8 to +12.9 | 5 | 1
Chinese | predict | reference | -1.6 | -6.5 to +3.2 | 1 | 3
Chinese | predict | erased | +8.1 | +2.4 to +14.5 | 6 | 0
Chinese | predict | direct | +4.8 | +0.8 to +9.7 | 4 | 0

### Other placements

Language | Reader | All four with question erased | Words with distractions | Unaltered words | Two drawings, individual hits
---|---|---:|---:|---:|---:
English | reference | 0/196 | 88/196 | 104/196 | 300/392
English | base | 0/196 | 120/196 | 125/196 | 66/392
English | direct | 0/196 | 112/196 | 125/196 | 315/392
English | predict | 0/196 | 115/196 | 125/196 | 300/392
Chinese | reference | 0/124 | 13/124 | 16/124 | 131/248
Chinese | base | 0/124 | 20/124 | 21/124 | 21/248
Chinese | direct | 0/124 | 21/124 | 21/124 | 158/248
Chinese | predict | 0/124 | 17/124 | 19/124 | 157/248

In the separate retention study, each of 385 ordinary pages has two questions and two prints. Percentages below give equal weight to the component collections. The [full record](result.json) reports those counts and the two earlier illustrated panels.

Print | Reader | Spelling (%) | Location (%)
---|---|---:|---:
sans | reference | 32.8 | 34.6
sans | base | 42.2 | 44.8
sans | direct | 41.4 | 43.8
sans | predict | 41.1 | 43.4
serif | reference | 36.0 | 36.2
serif | base | 41.4 | 43.3
serif | direct | 40.8 | 41.5
serif | predict | 40.3 | 40.9

### Learning cost

One RTX 4090 D trained each adapter for 32,373 updates. The meter covers the whole board inside each training interval. It excludes host energy and the earlier backbone and detector training.

Fit | Seconds | Peak allocated GiB | Board kJ
---|---:|---:|---:
Direct | 520.7 | 8.85 | 149.5
Predict | 661.3 | 8.88 | 190.8

Each fitted reader needs 21,220,863 entries including the alphabet assignments. Both omit the training-only prediction map at inference. Compared with the 2,127,532,032-entry generator this gives a 100.26-fold parameter ratio. The generator was not measured on these edited pages. This ratio says nothing about equivalent accuracy or speed here. Both readers return crops from the observed paragraph. The study tests their use of context, with no claim to have deciphered the historical meaning of a depicted sign.
