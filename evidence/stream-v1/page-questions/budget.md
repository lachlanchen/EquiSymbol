# How a page crowded out its own questions

[Size bound in Lean](../../../research/formal/TranscriptBudget.lean) · [kernel record](kernel.json) · [application](../../../equisymbol/document_eye/page_dialogue.py) · [protocol](protocol.md)

Consider one completed photograph-and-question request. The model has predicted its stop and has not inserted that last symbol into its key/value history. If $R$ is the total prefix and all decisions including the stop, the live cache has $R-1$ positions. The next request adds an end marker at that final position. Count the remaining role markers, newline and words of the fixed instruction in $c_i$, the new photograph in $v_i$ and decisions including stop in $a_i$.

$$
R_{i+1}=R_i+c_i+v_i+a_i.
$$

All increments are nonnegative. Each intermediate prompt and reply fits inside a capacity $C$ if and only if $R_0 + \sum_i(c_i+v_i+a_i) \leq C$. For $n$ further questions of total charge at most $b$ each, the necessary and sufficient worst-case condition is $R_0+nb\leq C$ when all charge lists in that range are admissible. A list with every entry equal to $b$ attains the bound. The criterion concerns storage. Natural stopping, correct evidence and legible marks are separate events.

## Substitution in this model

The first prompt is capped at 3,072 positions. The old [grid](../../../equisymbol/visual_dialogue/reading_field.py) for an unattached picture uses between four fifths and all of the assigned budget. An image assigned a whole page's 2,560 positions consumes at least 2,048. With an initial request above 2,048 and a 6,144-position history, two such additions cannot both fit. The entire earlier four-question panel satisfied the initial condition.

The revised reader keeps the original page in its first grid. It gives each follow-up on that same page at most 384 image positions. We test that the tokenizer charges at most 32 further positions per request, outside the image and response. With up to 64 decisions per request, the first and six further bounded replies need at most $3{,}072+64+6(384+32+64)=6{,}016$ positions. At the application allowance of 192 decisions, a first and four further such replies need at most 5,696. A question with no page in memory may itself be a whole sheet. It retains the original image resolution. No earlier turn is dropped or transcribed to save space.
