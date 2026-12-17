# Keeping the optical front end unchanged

[Preliminary comparison](trial.json) · [Original implementation](https://github.com/lachlanchen/EquiSymbol/blob/8bfd635a/equisymbol/reading_schedule.py) · [Original decision](protocol.md)

The trace passed its three synthetic shape checks. On 64 training pictures, with two questions each, the 128 repeat calls were identical. Against the unmodified reader, however, all 128 failed the optical confidence tolerance and 36 changed the bounding rectangles. The worst change in camera confidence was 0.00749. The trial failed before any held reading.

The prediction of where to cut a line precedes the new segment reductions. We therefore leave the original camera and its input conversion completely intact. Only the consecutive segment reductions and prior conversion of linear weights remain. Repeat the identical training comparison with all original thresholds, interleaving, edit and undo checks. Use the original decision on the full panel only on passing this training check. Keep the failed trial and both sets of training observations. No comparison examples enter this correction.
