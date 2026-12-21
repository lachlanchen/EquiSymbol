# Finding the drawing, choosing its role and returning its ink

[Protocol](protocol.md) · [Printed material](printing.md) · [Line reader](../../../equisymbol/visual_dialogue/ink_slots.py)

## Where one mark ends

In a grayscale rendering, locate bands of nonwhite rows, joining gaps of at most three rows and ignoring bands shorter than three. Preserve column coordinates. Centre vertical bands in forty rows, resampling taller bands vertically. For off-white pages where more than half the pixels are nonwhite, use a global Otsu threshold for foreground proposals only. The input to the learned reader consists of two bit planes showing foreground and dark strokes. The public return uses the colour values of the original rectangle. The layer assumes upright print with horizontal lines. A damaged or continuous background can break this assumption.

A convolutional network reduces height, retains every horizontal position, then integrates neighbouring columns with dilations 1, 2, 4 and 8. It predicts three log odds per column for being inside a drawing, its first column and its last column. Collect two 160-column views per drawing, one randomly offset around it, the other sampled without reference to its location. Include the other drawings visible in either view. For training use binary cross entropy weighting positive edge examples by ten and all other entries by one. Optimise the network with AdamW, batches of 128, gradient norm limit 1 and weight decay 0.01 for 20 epochs. The learning rate falls from 0.002 to 0.0002 on a cosine, seed 1200408. Retain the last update.

Legal endpoints are the starts and ends of non-white runs in each band. A drawing can contain multiple strokes and blank columns. Give a candidate the sum of its coverage logits, its left endpoint logit and its right endpoint logit. Choose the maximum sum over non-overlapping candidates, allowing an empty selection. If $D_j$ denotes the best score through run $j$ and $C(t)$ is the sum of coverage scores strictly before column $t$, for each run $[l_j,r_j)$ use

$$
D_j=\max\left(D_{j-1}, C(r_j)+b_{r_j-1}
  +\max_{i\le j}\{D_{i-1}+a_{l_i}-C(l_i)\}\right).
$$

Every solution either skips run $j$ or finishes a last group starting at some $i$. In the latter case the best disjoint earlier solution is worth $D_{i-1}$. This proves the recurrence with $D_0=0$ and runs numbered from one. The inner running maximum and the winning predecessor at each step give linear time including traceback. Keep the skip on a tie and the earliest start on an inner tie. Retain up to 12 groups by score per column, restoring reading order after selection. Tighten the selected rectangles to the original ink.

## Hiding a drawing without moving a word

Erase the proposed rectangles on a copy. In each band use the surviving printed columns to delimit gaps. Place one frame per proposal at evenly spaced centres within its gap, anchoring the row to the surviving print. Retain the old rectangles in parallel. Both appearance conditions use the same centre addresses. The intact condition sees the original page while the common-frame condition sees the erased copy. The teacher also uses frames in the edited view during fitting, made from the known training placements.

A useful guarantee is conditional. If a swap leaves the erased page, band limits, count in each gap and order of slots fixed, it gives identical framed images and candidate addresses. The frozen computation for the same question then receives identical inputs. Choosing a fixed slot returns the new occupant at that position. There is no corresponding guarantee when a change of outline breaks the detector. Record how often both projected centres and framed images actually coincide under the swap. Returning a fixed slot independently of the question fails one of the two requests.

## Predicting the hidden print

Use the same typed prompt for all arms. Take the 2,048-dimensional state of the last prompt position and the grid of page states after block 18 from the installed vision-language reader. For each candidate use the bilinearly interpolated local state, averaged equally with an average over the three by three neighbourhood of its nearest position, clipped to the image. Centre and scale the page states as in the earlier [quotation reader](../visual-quote/). Use a 64-dimensional linear projection of each candidate and a separate one of the prompt state. Normalise both to unit length and use the softmax of 16 times their dot product. These two matrices have 262,144 trainable entries together. In the transfer control use the original Predict weights for ordinary print with exactly the same extraction and decision. With no candidate, abstain. Break exact ties in reading order.

Let $p_i$ be the probability assigned to the $i$th slot of the edited page. Let $t_i$ be the mean centred representation of the original printing that the drawing replaced. Compute it once from the cached, unedited training prefix, using the enclosing boxes of the original printed characters and the visual positions they cover. Weight each character equally and each visual position by its fraction of the character box. No states from the intact page are needed at test time.

Place minimises $-\log p_y$ where $y$ is the requested location. Predict minimises $\|\sum_i p_i t_i-t_y\|^2/2048$. The two updates start from the same ordinary-print Predict weights. Use both questions independently, randomised batches of 32 pages, 24 epochs, AdamW, weight decay 0.01, cosine decay from 0.001 to 0.0001 and gradient norm limit 1, seed 1200408. In both cases use the last update only. Keep both heads even if their effects disagree. This comparison uses supervision from the known positions of the removed words. A successful quote would establish a use for a visual address in a substituted paragraph. It cannot establish general comprehension or recognition of the mark in isolation.
