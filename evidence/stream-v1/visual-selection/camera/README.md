# From a continuous printed page to the original answer image

[Plan](plan.md) · [Source addresses](material.json) · [Answer records](freeze.json) · [Results](result.json) · [Recount](verification.json)

Can a question select a region of an image with no character grid? We used the same 172 MLQA articles as the [separate-rectangle study](../), with both original questions typed. We rendered each article in a proportional 28-pixel face. A second image added a lighting gradient, blur, Gaussian noise and JPEG compression. The learned camera received the whole image without the layout, language tag, coordinates or answers. It estimated the writing direction, lines, character proposals and cuts. These conditions preserve the language content and vary the imaging path. They are controlled renderings, so the scores do not measure accuracy on physical photographs.

Three views used the same 153,055 cuts, 150,169 with provisional letters. The original view uses the cells directly. The reading view substitutes the camera's proposed type when the native alphabet supports it. The dual view retains those lexical features and reads the original intensity information. The [joint interval model](../fit-joint.json) always returns the selected original cuts. All 2,064 streams were verified. The comparison took 405.48 s on a single RTX 4090 D with 0.49 GB allocated at peak.

| Image | Questions | Attainable | Original | Reading | Dual | Both in article, original / reading / dual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English clean | 192 | 186 | 4 | 88 | 85 | 0 / 21 / 21 of 96 |
| English damaged | 192 | 186 | 5 | 86 | 74 | 0 / 20 / 17 of 96 |
| Chinese clean | 152 | 151 | 1 | 14 | 19 | 0 / 1 / 2 of 76 |
| Chinese damaged | 152 | 152 | 1 | 14 | 17 | 0 / 1 / 0 of 76 |

An interval qualifies when it includes at least 90% of the ink of **every** required nonblank character and at most 10% of each other character. “Attainable” asks whether any legal interval satisfies that requirement. For complete ink and zero foreign ink, dual answers fell from 85 to 81 and from 74 to 69 in English, with 19 and 17 unchanged in Chinese. The [scores](result.json) separate the proposed text, physical coverage and the feasibility of the cut. Correct coverage can coexist with a wrong reading.

On clean articles the dual view gained 21.88 percentage points for both English answers against original crops (95% interval +13.54 to +30.21). In Chinese it gained 2.63 points (0 to +6.58). Against reading, dual changed English by 0 points (−7.29 to +7.29) and Chinese by +1.32 (0 to +3.95). Each comparison required a positive lower bound in each language. Neither passed.

On clean Chinese pages 151 answers had a qualifying interval but the dual reader found 19. Better cuts alone cannot explain that gap. The [free generation comparison](../../reading-layer/transfer/) separately tested how recognition errors affect wording without giving the model candidate answers.
