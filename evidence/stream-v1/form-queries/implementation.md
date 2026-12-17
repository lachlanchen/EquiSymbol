# Training implementation and checks

[Registration](training.md) · [Training inventory](course.json) · [Camera](../../../research/form_queries/camera.py) · [Appearance](../../../research/form_queries/spelling.py) · [Relations](../../../research/form_queries/links.py) · [One-page API](../../../equisymbol/form_reader.py)

One camera update uses sixteen crops. Cycle through all 71,999 centers in shuffled order. Use the anchored center first for a collision and otherwise the smallest entity, in stable source order for a size tie. The loss adds the focal object loss, Huber losses of offset and log extent and the generalized overlap penalty to 0.6 times role cross entropy.

Each of 128 strip pairs uses one original region and a printed counterpart. For the two print families compute both pairings in the same update and average their losses. Add 0.25 times the loss between the two printings, with the same equivalences. Alternate uniform samples with blocks of eight questions from one form. Minimize log loss in both directions. All three inputs have independent nuisance transformations.

The 12,562 training links connect entities in the original documents. Score each source or destination region with an overlap of at least 0.3 against an annotation. Split its target mass in proportion to cubed overlap. Use all combinations of source and destination proposals except the diagonal. The three losses are the log losses on the source, transition and summed destination with these soft targets. In the role term, a query or value needs an overlapping proposal of the corresponding type. Charge positive matches five times the cost of negatives. Weight the role loss by 0.6. Supervise the roles of all proposals even if one end of a link is missing.

The numerical checks use synthetic and training pages. Pixel identity, finite gradients and normalized route sums are implementation tests. Only the later closed validation comparison can establish usefulness on new documents.
