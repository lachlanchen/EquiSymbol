# One unencoded sign in a Chinese sentence

We substituted a historical drawing for one character in each of 586 modern Chinese Wikipedia passages. The image and the sentence appear here together by design. The photographs and scans come from [Hanziyuan, EVOBC and OBIMD](../heritage-plan.md). Each passage contains 24 visible characters to the left and four to the right. No character name accompanies the image.

| Development reading | Correct / 586 |
|---|---:|
| Eight optical candidates plus four language proposals, best possible membership | 562 |
| Image, prefix and suffix | 554 |
| Image and prefix | 543 |
| Image alone | 465 |
| Most probable single-character in-alphabet token from the prefix | 274 |
| Image with another passage | 239 |
| Passage with another image | 223 |

With the image coefficient fixed at one, the [development search](fit.json) chose one for the log probability of the proposed spelling and 0.75 for the log probability of the next four characters. The latter term made eleven corrections and introduced no errors relative to the selected prefix fusion. Against the image alone there were 91 gains and two losses. The [recount](dev-result.json) separates results by source and by token length.

The 333 target characters occur with unequal frequency. These are tuning results. No test decision follows from them. The [protocol](plan.md) reserves a separate drawing and passage partition for the fixed coefficients. Changing a reading leaves the original image and its reversible address intact.

The complete development search and controls took 1,049 seconds on one CPU core. The largest discrepancy between cached and independent direct language scores was 0.000039 nats. The weights come from pretraining update 57,344. Later language training cannot change this comparison.
