# Comparing a quotation in two overlapping views

A question and a complete article can contain thousands of pictures. The [reader](../../../../radial/stream_scroll_reader.py) carries the whole question into every window. A window predicts a logit $s_i(a)$ at each visible absolute answer interval $a$. The network trained with a softmax within that window. Adding a different constant to each window leaves all those training probabilities unchanged. Taking the largest **logit** across independently scored windows is sensitive to this arbitrary choice.

## What can one overlap tell us?

Let $O_i$ be the set of intervals visible in both views $i$ and $i+1$. For $a$ in that set let $d_i(a)=s_{i+1}(a)-s_i(a)$, with average $m_i$. Fitting one translation $c$ has the exact residual decomposition

$$
 \sum_{O_i} (d_i(a)-c)^2
 = \sum_{O_i}(d_i(a)-m_i)^2 + |O_i|(c-m_i)^2 .
$$

The centered terms add to zero. The unique least-squares translation is $m_i$. Its residual measures disagreement on the shared answers, including those with low probability. With $b_0=0$ and $b_k=\sum_{i<k} m_i$, give an interval the mean of $s_k(a)-b_k$ over every window containing it. Count it once in the final competition.

**Exact invariance.** Adding any $u_k$ to window $k$ adds $u_{i+1}-u_i$ to each corresponding mean difference. This telescopes to $u_k-u_0$ in $b_k$. Every corrected score consequently changes by $u_0$. This holds even with arbitrary disagreement between views. It preserves every tie. If the views are restrictions of one global field plus window-specific constants, this also recovers that field up to a common constant.

**A limit for long pages.** Suppose $s_i(a)=g(a)+u_i+e_i(a)$ with every error bounded in magnitude by $\epsilon$. Each local shift estimate is within $2\epsilon$ of $u_{i+1}-u_i$. By the triangle inequality the cumulative error after $k$ comparisons is at most $2k\epsilon$. For $M$ views, each averaged score is therefore within $(2M-1)\epsilon$ of $g(a)+u_0$. A gap exceeding twice that bound preserves the winner. The observed overlap residual alone cannot bound the unknown $\epsilon$. Two views can agree and both give the wrong answer.

## Coverage and physical return

A question occupies $q$ glyphs, leaving $C=960-q$ positions. With $C\ge384$ we take starts on the four-glyph grid, at most $C-192$ apart. For the last full window before a start $s$ leaves the running set, even an answer extending 95 cells past $s$ is still visible. In the last view, clip only the candidate set at the actual end of the source. Every valid start and length has been considered by the time that row is retired. The [running calculation](../../../../radial/stream_scroll.py) stores a bounded frontier of score rows. Ignoring the input, output and diagnostics, this uses $O(96 C)$ numerical working space and time proportional to the number of visible interval scores. Each neural window still incurs attention and visual processing.

Encode the zero-based start as three radix-64 digits, then the length minus one as a fourth digit with alphabet size 128. Each digit indexes a Walsh row interleaved with its complement. This gives $(64+64+64+128)/4=80$ bytes, half the bits set in every packet. For a factor of width $n$ the minimum bit distance is $n$ and the bounded decoder corrects fewer than $n/2$ bit flips in that factor. Concatenated distances depend on which digits change. Equidistance of the entire **expanded** alphabet follows from the tensor product of the four orthogonal signed rows. Expansion is unnecessary to return pixels. The original 288-byte address protects its single start digit more heavily, but its coordinate range ends at 1,024. None of these channel properties ensures that the reader *chose* the intended span.

The [Lean source](../../../../research/formal/StreamScroll.lean) and [kernel check](../../theory/scroll.json) cover eleven real and integer results including the retiring row, start digits, least-squares identity, shift invariance, error accumulation and strict margin. The fitted logits, floating point implementation, packet recovery and interpretation of a selected answer require separate checks. See the [experiment](design.md) and [input counts](inputs.json).
