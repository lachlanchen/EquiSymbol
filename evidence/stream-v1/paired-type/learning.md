# Learning the second set of visual marks

This numerical specification precedes any fit in the [bilingual camera study](protocol.md). Only training pages and font files enter the new optical course. The same paired camera index encodes both trials.

## Reading a frame

Let $z(x)$ denote the final 192 numbers of Lines at one image frame. The normalized parent has 97 possibilities, namely no emission, 95 printable ASCII shapes and an extension event $e$. An extension can emit 8,192 symbols including one literal crop. Its conditional probability on coordinates $(i,j)$ is either an unrestricted affine softmax (Table) or

$$
      q(i,j\mid x,e)=
      \operatorname{softmax}(U a(x))_i
      \operatorname{softmax}(V b(x))_j .
$$

Here $U$ and $V$ are orthonormal contrast matrices for 128 and 64 outcomes, constructed by the same Helmert rule as the first 97-way decision. Each contrast vector is affine in $z$. Row and column labels are zero-based and the first maximum wins each tie. Compare the largest conditional mass times $p(e)$ with all direct alternatives. If $p(e)$ is strictly below the leading direct mass, there is no need to evaluate the conditional law. Blank has priority, then the direct visual alphabet, then the extension in row-major order. Do not apply a language constraint when choosing a character. Carry the raw crop and the proposed reading separately.

Use a fixed partition of the native tiles themselves. Supplement the printable Latin repertoire with common punctuation and non-Latin characters in descending order of frequency in the supervised Chinese passages. Fill any remaining slots with GB2312, Big5 and then unified ideographs in order. Require a primary font address and unique physical readback. Represent an unregistered character with a reserved slot, preserving its actual crop on output. Form a complete binary tree by recursively splitting at the median on the most variable coordinate of the reduced grey tile. Tie by original tile digest. Use the even decision depths as the seven bits of the row index and the odd depths as the six bits of the column index. The partition is independent of output wording in the test questions.

## Objective

Train exactly the ordered CTC sum for the target sequence. A contributing path contains only blank and the actual target symbols. Project at each frame onto that set and assign the remaining mass to a supplementary symbol that never figures in the transcript. Use consistent addresses for duplicates, so an intervening blank is still necessary to repeat a mark. To keep the complement well-conditioned, halve each retained mass before taking the complement. Every alignment over $T$ frames loses a common factor $2^{-T}$, hence subtract $T\log2$ from the resulting negative log likelihood. Use natural logs and the mean over examples of length-normalized losses.

For Table the full conditional normalizer is required. Evaluate it on the rows with at least one extension target. For either method use float32 log-softmax and CTC after mixed bfloat16 matrix operations. Gather only necessary columns. When a row has no extension target, its likelihood depends on the root and is constant in the conditional logits. Check the formula and the first derivatives against an explicit joint CTC, including repeated extended shapes, an escape and a direct-only row. Ordinary decoding uses float32. No target-conditioned alphabet is available to the deployed reader.

## Input and optimization

Use 65,536 Chinese segments of 24 positions from the authenticated passage rows, and 32,768 strings of 24 from repeated independent permutations of the non-escape extension. Make spaces visible as whitespace advances. Use Noto Sans regular and bold, Noto Serif and Droid Sans Fallback as available. Give a fallback font only to missing symbols. Reject lettering that cannot be painted. Rasterize at sizes drawn from 16 through 35 pixels with small spacing changes. Fit to height 32 by width 768 with horizontal padding. Vary actual letter height, width, contrast, blur, optional noise and compression. Reuse all 98,304 previous English strips without changing their image bytes. Replace only the target index of the old literal escape by its extension index. Check that no trajectory requires more than 192 frames.

Order the two streams separately by deterministic PCG64 permutations. Join 48 of each per update. Use seed 30270119 for initialization, 30270120 for the permutations and 30270121 for Chinese rendering. Start both networks with exactly the same original Lines shared weights. Initialize only the new affine classifiers from the default linear-layer law. AdamW with default moments, 0.01 weight decay and global norm clipped at 2. Use 768 steps of linear warm-up from zero to 0.0008 followed by cosine decay to 0.00004. Use the same rate throughout the network. No teacher answers or pseudo-labels. The separate [masked-prediction comparison](../printed-lines/) did not give a retrieval advantage. Its extra predictor is absent in both new fits.

Use the first 32 English, 32 Chinese and 32 shuffled training strips for the fixed in-course diagnostic. For an independent optical check within the training population, render the next 384 legal Chinese examples from different starting addresses and 384 full-alphabet strips with a separate seed. Include both familiar fonts and a font withheld from the new optical course. This is distinct from the measured question panels. Keep the two final states irrespective of these readings. Check exact restore after the last update, preserve all optimization and timing logs, and report the costs of the conditional layer, the camera, and the downstream system separately.
