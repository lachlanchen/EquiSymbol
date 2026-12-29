# Variable question length

The first resource check at `77809a58` failed before the first training step. A short question next to a long one can leave more than 224 positions free after the question separator, including alignment padding. The assembler tried to fill all 228 free positions of one row from the 224-column buffer. The check stopped before a forward pass. The log has SHA-256 `0e86dc56bdf936d58e390b773b178e7ea9fb506e9c4c46d3229833fe11f73c5a`.

Only the available buffer columns are now assigned. All further positions remain padded. The test places 3- and 80-mark questions in the same group of 224-mark pages and checks their original cells and trailing padding. The lesson and source manifests are unchanged.
