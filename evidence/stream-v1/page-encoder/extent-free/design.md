# How far does a visual answer extend?

Thirteen English answers in the [pictured XQuAD census](../scroll/inputs.json) exceed 96 glyphs. The earlier interval reader cannot return any of them intact even if it finds the first glyph. Increasing the width of its output grid to the page length would charge every possible pair of endpoints. Can the existing 381,666 parameters learn to point across any distance on a page, with exact decoding and fewer evaluations?

## One change to the loss

Use the same last shifted checkpoint, image inputs, common schedule of 14,830 updates, optimizer and training batches as **More** in the [parallel comparison](../glance/parallel/plan.md). Compare against More, preserving its recorded weights and costs. Replace the single normalization of the 96-wide diagonal band by a marginal over starts and a conditional over all subsequent inclusive ends. All supervision comes from the same sets of valid training intervals. The two distributions need only the original outputs $a,b,u,v$ of the visual reader.

$$
P(i) = \mathrm{softmax}(a)_i,\qquad
P(j\mid i) = \mathrm{softmax}_{j\ge i}
(b_j + u_i^\top v_j/\sqrt{32} + L_{j-i+1}).
$$

Pad neither distribution with question or margin positions. For lengths $d>96$, set $L_d=L_{96}+\log(96/d)$. The old loss assigned zero probability to every longer answer. A logarithmic continuation permits them but supplies no long positive examples. Compute negative log summed mass at every training answer, including repeated locations. Evaluate end rows only at supervised starts. Do not use a secondary objective, condition on a candidate transcription or learn a new output projection. A test of actual long supervision requires another training comparison.

[XLNet](https://arxiv.org/abs/1906.08237) uses conditional endpoints. [Fajcik and colleagues](https://aclanthology.org/2021.mrqa-1.2/) study the distribution over answer spans. Exact search using an upper bound on extensions has a long history, including [neural translation](https://aclanthology.org/D19-1331/). Here the unit of selection is an intact sequence of original glyph images, including pictures without names. Test whether the number of evaluated endpoint pairs can be reduced while preserving the decision of this particular visual reader.

## Exact decision

Evaluate start rows in descending marginal probability, in blocks of four. Ties within that order use the earliest glyph. Stop when the largest unvisited marginal is strictly below the best joint probability. On equality, continue. Keep every start up to the certificate, including the first and first four as truncation controls. Resolve ties among answers by earliest start then shortest length. Compare against exhaustive evaluation on genuine outputs and ties on synthetic pages. Charge all padding and mention the quadratic worst case. The shared attention trunk still looks at the whole page.

Transmit start and length minus one as six complementary Walsh factors of order 64, 96 bytes total. Each corrects up to 31 flipped bits. The factors are individually equidistant. The concatenated code has distance proportional to unequal digits. Check original RGBA bytes through packing, correction and re-entry. A coordinate has meaning only relative to its source.

## Comparisons and decision

Use all 903 [additional MLQA articles](../glance/fresh.json) and the 1,190 English and 1,190 Chinese [complete pictured XQuAD paragraphs](../scroll/design.md). Use the original membership, glyph addresses and text-independent input hashes. Keep prior exposure visible. Give each question unit weight and bootstrap whole articles within each test and language, using 10,000 paired PCG64 draws with seed 170402. Report the 2.5th and 97.5th percentiles. Repeat each request with its question ink and cross-field matches removed. Compare against More on these identical pixels. Use the same global visual expansion as the scroll control for longer paragraphs, without altering the 96-cell width of More. No answer key enters inference. Retain all failures, including the 13 length exclusions of More. Keep both raw glyph recovery and acceptable address accuracy. Archive source commitments, endpoint evidence, search certificates, packets and authentic emitted glyphs before joining targets. Keep case files private.

Require each language and collection to clear a lower confidence limit above −3 percentage points against More, and above zero against erasing its own question, before recommending the replacement. Report every outcome on those thirteen cases, the fraction of starts and endpoint pairs evaluated and how often the two truncated searches change the choice. An improvement on the long stratum requires at least one new exact answer longer than 96 glyphs. Keep the original optional for comparison. No deployment substitution on failure. Archive the final fit even if it loses.

For batch one on the first 16 XQuAD paragraphs per language in source order, compare the conditional reader, identical exhaustive weights and More. Use one warm sweep then five rotating measured sweeps on a single CPU core and on the same single GPU, including input ink, synchronization and protected output. Separate time in the selector, returned bytes and total time. Use one 4090 D, at most 18 GiB allocated GPU memory, two host cores and 14 GiB RAM per training or emission run, one hour each. No concurrent heavy jobs. Cap CPU checks at one core, 5 GiB and two hours. No swap. Use only the last optimizer state. Resume an interruption only at a verified complete checkpoint. No benchmark-dependent selection.
