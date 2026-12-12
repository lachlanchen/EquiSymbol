# From a photographed spread to visible symbols

For the [full-page test](plan.md) evaluate the terminal [cell network](cells.md). Use the unmodified camera as the control and as fallback when the proposed layout does not have sufficient vertical support. The letter assignment cannot affect the coordinates, order or image contents of a cell. A distinct source plane retains ink outside the proposed cells.

## Development choice

Use maximum sides of 768, 1,024 and 1,408 pixels and thresholds of .45, .62 and .77 on the merged centre votes. At each setting try three readings. The first pads each predicted cell to a 26-pixel square within a 32 by 40 window, shrinking its sampling box by 2%. The second estimates an ink extent inside the predicted cell before fitting that square. The third gives equal weight to full-cell views at 24 and 28 pixels and the trimmed 26-pixel view. Recognition sees local contrast in the red channel. The image stream retains the unmodified original colours, transparency and integer coordinates. Order fitted columns right to left and the cells in each column top to bottom. See [the code](../../../radial/stream_print_columns.py). Require groups of four or more aligned centres to cover at least eight cells and 58% of the accepted centres.

Report all 27 development errors. The comparison, margin and tie rule are in the [registration](cells.md). The selected configuration uses no lexical table, language-model rescoring or answers from other pages. Even if retention fails, test the best new configuration as a labelled diagnostic and retain the old default. On the first two development books compare up to the first 512 accepted cells under that policy, in page order, with both a full-vocabulary recurrence and a separate full enumeration of possible starting and ending frames. Compare whole-string probability, winners and measured CPU time. Require exact agreement on winners and absolute error below 1e−8 on winning probabilities.

## One glyph at a time

A request for a single symbol accepts every CTC path with exactly one nonempty run of that symbol surrounded by blanks. A sum over frames alone would overcount some runs and include paths that write several symbols. Let z, a and s be the mass of the all-blank path, paths with a live run, and all valid paths. Initialize to (1, 0, 0). For a blank of mass b and a glyph of mass p, update

    a′ = (z + a) p       s′ = s b + a′       z′ = z b.

A glyph likelihood factors into a group and a conditional member. Substituting its group probability for p can only increase s. Average these bounds over the normalized views and open groups in that order. Stop only when the greatest remaining bound is strictly below the best realized probability. This preserves ties, with the first alphabet entry resolving a tie. The [Lean proof](../../../research/formal/StreamOneRun.lean) covers the list of finite paths, monotonicity, nonnegative pooling and retention of the complete maximum set over the reals. The [implementation](../../../radial/stream_single_ctc.py) uses binary64 after the optical features and continues near the numerical boundary. A sum of valid-path probabilities is neither calibrated confidence in the letter nor evidence that a cell contains exactly one sign.

Independently recover the visual stream from its portable file using the compact and Qwen vocabularies. Compare all four uncompressed channels against freshly cropped rectangles on the original page. Strip guesses from the transported pictures. Keep a hash and cost for the transmitted files. Neither the reference nor the hypothesized Unicode spelling may repair a recovered pixel. Count the words, address bytes and local bitmap storage separately.
