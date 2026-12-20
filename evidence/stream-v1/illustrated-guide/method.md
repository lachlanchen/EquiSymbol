# A visual return after a mark

[Question and decision rules](protocol.md) · [Source selection](selection.md) · [Printed geometry](../../../equisymbol/visual_dialogue/illustration.py) · [Return path](../../../equisymbol/visual_dialogue/reattach.py)

## What comes back to the reader

The reader sees the page and the request as two pictures. The first language block receives a grid of projected visual vectors for the page. At that boundary take the vector at each merged page cell, before any language attention. For row $j$, let $A_{jk}$ be the area of overlap between grid cell $k$ and the row rectangle, divided by the rectangle's area. The area calculation uses the grid edges in original picture coordinates. The rectangle spans the label and the quotation, omitting the printed row number and the header. A vector can still carry information about other cells through vision attention. The rectangle describes the sampling region, not isolation of its content.

Pool $v_j=\sum_k A_{jk}h_k$. In the address condition, feedback $e_j$ is the original reserved embedding plus the digit embedding. The return condition changes it to

$$e_j+\tfrac12\|e_j\|_2\,v_j/\max(\|v_j\|_2,10^{-12}).$$

Use float32 for pooling and this addition, then return to the original state precision. The change has norm at most half the original norm. An empty visual direction contributes zero. Read the mark itself and its boundary to choose $j$. Ordinary text and the stop are unchanged. One computation of the page suffices, and no parameter is added. The displacement condition retains every original address and adds the next row's direction, wrapping the last to the first.

## Training

Initialize both conditions with [the completed book reader](../visual-library/fit.json) and a new zero-initialized switch. Use [Split](../inline-glyphs/conservation.md) in both. Use the original mixed writer's batching algorithm, PCG64 seed 1200362, 16 requests per update, at most 4,096 padded positions and 192 path labels per microbatch. Each update draws two requests of each of four kinds from each of two domains. The two kinds of external prefix are the two given images. The schedule gives 1,024 updates in a single pass. Update the inherited residual factors and switch only. Use AdamW with $(0.9,0.95)$, decay 0.01 and norm clipping at one. Warm up over 32 updates to $8\times 10^{-5}$ for the inherited residual and twice that for the switch. Cosine decay ends at a tenth of those rates.

Average negative log likelihood over the supervised part of each reply, then average requests. Of 34,789 image positions, 8,192 are external interventions. The predicted positions are 26,597 pictures, 126,782 ordinary spelling actions and 16,384 stops. The original first image in an intervention is supplied at the same feedback position as a generated picture. Do not include its log probability. The paired schedule has the same width, requests and targets for both conditions.

## Reading

The same title update opens pages in both conditions. An actual lookup and a supplied page can use one output only when the two page pictures and the ordered ink identities match, with an identical question. Keep the original failures when no entry opens. A missing answer receives zero credit. Give the right page under supplied and displaced reading, in equal groups with the same prefix marks. Address feedback has no visual term to displace. Use its original outputs as its displacement identity. Preserve wrong attachments, repeats, incomplete strings, empty replies, early stops and all 96-action caps. The 96 positions include an external image when supplied.

Report language pairs within family. One language of a two-caption test earns one only if **both** inserted images elicit the corresponding correct caption and a genuine stop. For the practical test require more than half of requests in each end-to-end domain and task, plus more than half of each domain's broad histories on supplied, renumbered pages. All comparative criteria and thresholds remain as registered. Record the same comparison for particular questions separately.
