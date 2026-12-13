# Leaving an unrecognized sign intact

A drawing may be absent from the set that a reader supplies. A model that only compares the alternatives can be sure of a poor match. With just two alternatives, the original rule substituted an unrelated picture **1,089 times in 1,264** when the correct sign was missing. Allowing the unchanged drawing as an output reduced that number to **24**. The rule still fails when many similar-looking alternatives are tried.

[Design](design.md) · [Calibration](fit.json) · [All comparisons](result.json) · [Independent check](recount.json) · [Local reader](../)

## Trying your own drawings

On the [local desk](http://127.0.0.1:8180/?examples=1), choose **Add sign**. Select one to five examples of a single identity. Repeat for a different identity. Leave the missing-sign option on and choose **Compare a file**. A selected example appears beside the original. You can keep either as the input to another question or download each as a one-cell `.eqg`. A saved `.eqb` holds the reference drawings and their compact keys. Treat it like the original pictures.

The command line uses the same scores and preserves both streams.

```bash
release=eb8a5174d545ce5a1012d03dc80df3e6323dcc32e2b3bd0aa9ff2efba0e32ce4
check=0beab4351b237da6b4acdfe33bbd6ad10439ba5b3d2142512d1927980c64c3f7
python -m radial.stream_example_bank --release "$release" \
  --sign first.png variant.png --sign second.png --out bank
python -m radial.stream_keep_drawing --release "$release" --verification "$check" \
  --bank bank/vocabulary.eqb --query scan.png --out result
```

The [CPU replay](runtime.json) restored all 39 test vocabularies and repeated 16,704 decisions across eight conditions. Every winner, decision and returned address agreed with the saved measurements. In the main comparison the median time was 3.61 ms per query with the model and vocabulary loaded. The first verification run stopped before opening the test drawings because it tried to iterate the container directly. The completed replay reads its cells. The optical model and acceptance rule stayed fixed.

The [browser check](web.json) included a correct match, an absent sign left unchanged, two false substitutions and one abstention for a sign outside the historical training inventory. Both a PNG and its reloaded glyph stream produced the same result on each case. Each downloaded input and answer matched the original bytes of the corresponding stream. Reading the wrong example consistently remains an error.

For questions about a historical character, the [article reader](../lookup/) can search the enrolled catalogue with one drawing.

## What the reader sees

Each position holds one original picture and a 48-byte key estimated from up to five examples. The caller can supply these sets without assigning text names. Neither the network nor the keys are updated on the test questions. The new decision adds two fitted numbers, a score for keeping the image and a threshold. The model always returns the source pixels alongside its answer, even if it chooses a candidate.

The partial model had never trained on the 2,477 identities in this comparison. We assigned 39 complete vocabularies to calibration and 39 different vocabularies to testing. The preceding model selection used the full development set. Here only the 1,380 development queries associated with the first 39 vocabularies set the new rule. Each of 1,264 test drawings of 297 identities was compared twice, once with its own vocabulary and once with the next vocabulary. Both choices are fixed independently of prediction scores. These drawings also appear in the preceding closed-choice test.

| Decision on 23 or 32 alternatives | Correct when present | Wrong when present | Substitution when absent |
| --- | ---: | ---: | ---: |
| Earlier relative probability | 975 | 65 | 425 |
| Recalibrated relative probability | 830 | 4 | 46 |
| Best cosine | 859 | 9 | 52 |
| Probability with a missing option | **859** | **5** | **51** |

Each column counts events among 1,264 trials. Missing answers and explicit refusals earn no credit for a present sign. The new rule gave 29 more correct matches than recalibration alone, a difference of 2.29 percentage points [0.83, 3.97] at the cost of five more substitutions in the absent group. The paired intervals resample whole query vocabularies. With these large banks, the new rule and the simple cosine cutoff gave the same number correct. Their paired difference was 0.00 points [−0.54, 0.45]. Both effects concern fixed weights and fixed candidate sets.

**Check prevalence.** Among the 915 matches, 859 were correct (93.9%) when present and absent questions were equally likely. If the queried sign occurred only one time in ten and the conditional rates stayed fixed, expected precision would fall to 64.9%.

## One confidence rule for different vocabulary sizes

| Slots | Present, correct | Absent, substituted | Best cosine, correct | Best cosine, substituted |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1,007 | 24 | 860 | 0 |
| 4 | 970 | 31 | 860 | 6 |
| 8 | 929 | 41 | 859 | 15 |
| 16 | 895 | 49 | 859 | 36 |
| 23 or 32 | 859 | 51 | 859 | 52 |

All columns again use 1,264 trials. The smaller vocabularies are additional tests using the same cutoff. Using **one** drawing per slot at full size reduced correct matches to 424. Eight of the separate 272 test drawings with no example anywhere were incorrectly accepted. In a deliberately difficult control each test drawing was compared to the most similar **wrong** vocabulary among 38. The reader substituted an unrelated example for 854 of 1,264 drawings. A large search across near duplicates needs another safeguard. The source image is the evidence to retain.

## Why absolute similarity matters

Let $K$ be the number of candidates, let $s_i$ be their cosines, and let $b$ be a shared fitted offset. Use

$$
p(i)=\frac{\exp(36s_i)}{K\exp(36b)+\sum_j\exp(36s_j)},\qquad
p(\mathrm{absent})=\frac{K\exp(36b)}{K\exp(36b)+\sum_j\exp(36s_j)}.
$$

Subtracting a constant from all similarities leaves every relative probability unchanged. It reduces the odds for any stored match by the exponential of that shift times 36. Duplicating every position doubles both the total known weight and the weight of the absent outcome. Their odds stay fixed. A single winning position is required, so a duplicated winner still triggers refusal.

For absence label $y$ in $\{0,1\}$ the derivative of binary negative log likelihood with respect to $b$ is $36(p(\mathrm{absent})-y)$. Its second derivative is $36^2 p(\mathrm{absent})(1-p(\mathrm{absent}))$, strictly positive for finite inputs. Both outcomes occur in calibration, so the derivative of the sum crosses zero once. The fitted offset was 0.15203. A unique candidate with adjusted probability at least 0.75696 was returned. A change of script, image quality or prior frequency can change how well this rule works. The formula models the decision to keep a drawing. It does not assign a linguistic interpretation.
