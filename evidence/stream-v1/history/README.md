# Recognizing a historical sign did not suffice for an illustrated explanation

The compact camera read **39 of 48** anonymous historical drawings correctly. None of the three answer routes returned the two requested original forms with the name and the marked Mandarin reading, even when given a typed character. This is the first [registered panel](plan.md), selected before generation. The other 48 families remain reserved. The calibration and training data for the [new illustrated writer](../illustrated/plan.md) exclude both sets.

## Where the chain broke

The compact assistant could consult the entry but had no local picture actions on this task. The frozen language and vision comparison, Qwen3-VL-2B-Instruct, saw the document directly and could not consult the index. The joint system could see the camera reading, consult the library and insert original pictures. Its learned consultation response **never selected the right title**. It wrote just a single hyphen or dash in 47 typed and 34 drawn cases. Lack of a usable address prevented the planned comparison with moved pictures. There were zero actual rotations. The joint route used two images nine times on each input type. None formed the requested pair.

| Source | Route | Right entry | Ended | Name | Pinyin | All three language checks | Right pictures |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Typed | Compact | 27 | 47 | 9 | 27 | 3 | 0 |
| Typed | Qwen alone | — | 0 | 46 | 37 | 0 | 0 |
| Typed | Joint | 0 | 23 | 35 | 20 | 7 | 0 |
| Drawing | Compact | 23 | 48 | 9 | 23 | 3 | 0 |
| Drawing | Qwen alone | — | 10 | 2 | 2 | 0 | 0 |
| Drawing | Joint | 0 | 10 | 27 | 10 | 3 | 0 |

Each denominator is 48. The language checks require an actual end within 192 actions, valid text, and presence of the head and a complete reading. A response may also contain contradictory information. The joint language difference from Qwen alone was 14.6 percentage points on typed entries (95% family interval 6.25 to 25) and 6.25 points on drawings (0 to 14.58). Using only the original picture for the partner's lookup also obtained no correct titles. Comparison with a compact answer with no image actions is a comparison of interfaces. It cannot by itself demonstrate superior image understanding.

## Fixed inspection of the first four families

Each row covers both the typed and anonymous version of the same request. A single model-based reading compared the actual outputs with the indexed fields. This check is descriptive, with access to conditions. It does not adjudicate the historical interpretation independently.

| Rank | Compact | Qwen alone | Joint |
| --- | --- | --- | --- |
| 1 | Both responses talk about a reading without giving the analysis. | The typed reply confuses script categories. The drawn reply gives a contradictory tone number and describes unavailable illustrations. | The typed explanation invents components absent from the reference. The drawn answer uses the same image twice and gives a sense without the indexed construction. |
| 2 | Both supply the reading alone. | The proposed typed decomposition is unsupported. The drawing is identified as another character. | The typed answer repeats the input image for different periods. The drawn answer repeats a mark and its name. |
| 3 | Both omit the character history. | The typed reply conflates script categories. The drawing is treated as a mathematical sign. | The typed response gives an image alone. The other repeats the sign with labels and numbers. |
| 4 | Both supply the reading alone. | The typed answer pairs the marked reading with a conflicting tone number. The drawn answer gives another head. | Both repeat picture and name without giving the account. |

The [sources](sources.json), [generation record](freeze.json) and [grade receipt](result.json) bind the outputs and private readings. The new intervention separates learning to select a literal title from learning to compose text and images, with one shared set of weights. It must still find the title itself.
