# Cost of grouping visible strips

[Method](surface.md) · [Trial design](fit.md) · [Independent packing checks](../../../research/glyph_composition/audit.py) · [Counts and epoch order](schedule.json)

We reconstructed every source tensor, output sample, literal choice and list of matching positions for the first of eight planned passes. Each pass covers 59,966,875 source marks and 1,027,331 decisions in 3,372 updates. The first pass includes 63,937,984 input positions after padding. Assembling and checking the batches on one CPU core took 91.5 seconds, with 866 MiB peak memory and zero swap.

The first 64 inputs of each of the nine training tasks give 576 examples for counting the work needed to find the next visible strip. Together they admit 60,982,127 intervals of at least two marks. Of these, 529,923 occurrences belong to 212,545 repeated classes. The others can compete through a single maximum scan per input. These counts exclude scoring individual marks, attention, index construction and image processing. They do not estimate end-to-end speed. Input order and equal weighting of the nine tasks can affect the proportion of repeated intervals.
