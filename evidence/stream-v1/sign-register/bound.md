# When is an extra sign worth keeping?

Suppose a page has three unspelled drawings, A, B and C. The stream reads A B B C C A. There is one slot for a picture. If the three literals cost 100, 11 and 15 bytes, retaining A saves 100 bytes. Reusing B and C saves only 26 despite the extra hit. These are the costs of the small [test instance](../../../tests/test_sign_register.py). The experiment uses lengths of compressed real drawings.

## Wire format and recovery

The [document camera](../../../equisymbol/scan_plane.py) projects each of the 95 named glyphs onto a different row of the order-128 Walsh matrix. Row 95 means unspelled ink. EQW1 adds rows 96 through 127 as register names. The camera, weights, answer and scale are unchanged. An application can retain a proposal whose spelling was suppressed even when its pixels equal an atlas glyph.

Each row has entries $(-1)^{\langle i,j\rangle}$, with binary inner product. For any two indices, the sign products cancel in pairs of columns differing in a bit on which the indices differ. Different rows therefore differ in exactly 64 positions. The earlier reader interprets every new direction as unknown. With at most 31 flips in a row the distance from its original is at most 31 and the distance from every other row is at least 33. The old receiver still reports an unknown for every new direction. The full receiver uniquely identifies the intended row. At 32 flips a tie is possible. Row zero has only positive signs. Concatenating each row with its negative gives an exactly balanced representation in twice the dimension if balance is desired.

The binary header uses little-endian fields. It contains an eight-byte version tag, the 32-byte fingerprint of the agreed atlas, a 32-byte content digest and the number of rows in four bytes. The next block contains sixteen bytes per mark in order, with the positive sign represented by one and the earliest column first in the high bit. One retention bit per mark follows, packed in low-bit-first order. Padding bits are zero. The remaining bytes are the literal drawings. A literal gives width and height in two bytes each, compressed size in four, then the zlib stream of its row-major RGBA samples. Content checking uses the corrected words. A damaged register instruction or literal is outside the sign correction guarantee.

A free register loads the next literal and stays live. A busy register renders the retained glyph and releases it unless the current retention bit is set. That bit is also the encoder's decision to keep the interval from here to the next use. Direction 95 consumes a literal without occupying a slot. Known directions arrive from the atlas. The decoder keeps at most 32 dynamic pictures between positions. A collected answer, compressed input, atlas, metadata, scratch buffers and literal currently being decoded cost additional memory. The limit counts pictures of variable size, not bytes of RAM.

## From a cache to a price

The same exact picture has the same literal cost wherever it occurs. Retaining it over several uses saves a separate load at every reuse. A retention that ends before the next use saves nothing. Extending one past that use can be split there without extra loads. Hence useful decisions correspond to the intervals between **consecutive** occurrences. Each interval includes its left endpoint and excludes the right endpoint.

Index these intervals by $e$ and stream cuts by $t$. Let $w_e$ be the literal cost and $A_{et}$ equal one when interval $e$ uses cut $t$. Maximize $\sum_e w_e x_e$ for $x_e\in\{0,1\}$ and $\sum_e A_{et} x_e \le C_t$. Here $C_t=32$. Each feasible selection can be transmitted. Release an expired slot, continue in that slot if the same drawing spans the next interval, and use the lowest free slot for any new retention. At a new interval the occupancy bound leaves at least one slot.

The [encoder](../../../equisymbol/picture_register.py) sends 32 units of flow from the start to the end of the stream. Time arcs move one position, with capacity 33 and cost zero. A reuse arc jumps from one occurrence to the next, with unit capacity and cost $-w_e$. Each unit traces the life of one slot, including idle time. The spare unit on time arcs never changes this limit. It leaves every forward time arc in the final residual graph. Successive shortest paths with integer potentials give an integral schedule. A graph is unnecessary if all intervals already fit.

Any nonnegative integer cut prices $p_t$ give an independently checkable upper bound on the saving,

$$
\sum_e w_e x_e \le
\sum_t C_t p_t +
\sum_e \max\left(0,w_e-\sum_t A_{et}p_t\right).
$$

To see this, pay the crossing prices for each selected interval and at most its positive excess. Each price can be paid at most $C_t$ times. A residual potential $\pi$ proposes prices $p_t=\pi_t-\pi_{t+1}$. The checker reconstructs intervals, capacity use and the bound directly from the ordered marks, recorded picture sizes and prices. It refuses unequal bounds. At equality no feasible schedule can transmit fewer bytes **with this header, atlas, literal codec, number of slots and per-row instruction cost**. The result does not bound a different tokenizer, a joint image compressor or the number of bits needed to convey meaning.

[Lean source](../../../research/formal/SignRegister.lean) · [Six checked declarations](kernel.json) · [Wire implementation](../../../equisymbol/sign_register.py)

The formal result gives weak duality and the byte optimum from equality for integer schedules. It is independent of the flow implementation. Wire semantics, correspondence of actual costs with weights, code recovery, slot assignment and the trained system require separate checks.
