# Script and sample counts help decide when to withhold a name

A 40-coefficient readout improves the [variant reader](../) by 1,378 accepted correct labels. Among 272 drawings whose character was missing, it cuts incorrect labels from 11 to two. It still loses 442 correct readings against the [older conservative classifier](../../../selective/). This keeps it experimental.

| Rule | Labelled | Correct | Errors | Errors on missing characters |
| --- | ---: | ---: | ---: | ---: |
| Earlier conservative classifier | 9,035 | 8,582 | 453 | 6 |
| Variant confidence | 6,897 | 6,762 | 135 | 11 |
| Same ranking, stricter development rule | 4,908 | 4,862 | 46 | 5 |
| Learn from four confidence measurements | 5,060 | 5,008 | 52 | 5 |
| Also use script probabilities and training counts | 8,505 | 8,140 | 365 | 2 |

The last four rows have the same forced answer on all 13,701 drawings. Each compares the same physical image to the same visual directions. The final rule has 95.71% precision at 62.08% coverage. Among proposed identities with one to four training drawings, only 36 of 552 received labels. Among 650 inputs classified as seal script, just 18 received labels and three were wrong. The new decision protects many unknown drawings at the expense of useful readings for rare forms.

## What changed

The [fit](fit.json) estimated two probabilities, correct and absent, alongside the remaining chance of a wrong answer within the inventory. The [design](design.md) left every development character out of the fit used to estimate its risks. It selected the rule that subtracts 256 times the estimated absence probability from the estimated correctness probability and requires a value of at least 0.28974. The production calculation uses the stored full-precision threshold. A proposed name and any confidence estimate remain separate from the returned picture.

Against the four-measurement version, adding count and script information yielded 3,161 additional correct labels and lost 29. The change was +22.86 percentage points of all drawings (paired 95% interval 21.76 to 23.98). Against the earlier conservative model it gained 589 and lost 1,031 (−3.23 points, interval −3.87 to −2.61). These are 10,000 paired resamples by catalogue character on a collection used previously. This does not establish transfer to new scripts.

The [CPU replay](replay.json) used the [same pixel measurements](../reader.json) on each original, with zero changed acceptances. Independent calculations reproduced the decisions and all four paired intervals. Eight fresh commands covered the first case of each acceptance transition, in PNG and single-glyph form.

```bash
pin=51dd8b6b709160fb0e51cfda1ae8421b71fbb6b596d359eb1f4fef75bf9b6220
python -m radial.stream_sign_confidence drawing.png --calibration "$pin" --out-dir local
python -m radial.stream_sign_confidence local/original.eqg --calibration "$pin" --out-dir reopened
```

The workstation needs the verified private inventory, camera and label release. Each output directory includes the original pixels and a stream that can be read without choosing a character.

[Sealed decisions](freeze.json) · [Scores by collection, predicted script and sample count](result.json)
