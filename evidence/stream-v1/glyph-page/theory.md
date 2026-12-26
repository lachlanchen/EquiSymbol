# Storing a page without a hidden picture

Let $P$ be the oriented RGB image, with white denoted by $w$. A detector supplies boxes $D_i$, either overlapping or empty in aggregate. Each word mark stores the restriction of $P$ to its box. Define $R$ to be white on their union and equal to $P$ elsewhere. The receiver starts with a white page and pastes two kinds of marks in order.

1. A fragment contains the exact values of $R$ in a small rectangle. These rectangles are disjoint and cover all of its nonwhite support.
2. A proposed word contains original, opaque ink. Even two proposals that overlap have the same value at every shared point.

Consequently if a pixel receives no paint it was white. If it receives paint, the last covering mark gives exactly $P$ there. No character prediction appears in this argument. The [formal proof](../../../research/formal/FragmentPage.lean) states the pointwise conditions and proves reconstruction, then injectivity. The decoder checks overlaps by rebuilding the proposals from the assembled page and repeating the deterministic crop plan. These checks detect inconsistent packets. They cannot attest who supplied the marks.

## Which fragments to keep

Partition $R$ into square tiles with side at most 32. For each tile recursively halve the longer side, preferring width when equal and rounding down at the first cut. Stop at side at most four. For node $v$ let $D(v)=0$ if it contains no ink and otherwise $16+4A(v)$, where $A(v)$ is the area of its tight nonwhite box. At a leaf use $D$. Else use

$$F(v)=\min\{D(v),F(v_L)+F(v_R)\}.$$

Each cover in this tree either takes a whole box or combines two child covers. Induction therefore proves attainment and minimality, including ties. If a split improves the charge with $k$ boxes of total area $a$, then $a+4k<A(v)+4$. A single surviving child box must contain the entire support and cannot improve. For $k\ge2$ at least five white samples must be saved. Where the tight envelope has at most four white pixels, recursion can stop immediately. The [nine Lean declarations](proof.json) include the arithmetic bound. The geometry assumptions are checked separately in the [tests](../../../tests/test_fragment_page.py) and the corpus audit. The optima concern local raw charges under these cuts. Lossless EQG compression, repeated-cell addressing, coordinate overhead and language-model computation have different costs.

## Local use

From the EquiSymbol checkout with the reader assets installed, choose new output names. The first two commands and editing use only the CPU. Viewing the reassembled page requires no fonts or character guesses beyond the shared EQG assets.

```sh
python -m equisymbol.glyph_page pack notice.png --out notice-marks
python -m equisymbol.glyph_page render notice-marks --out recovered.png
python -m equisymbol.glyph_page ask notice-marks --question 'Where is the entrance?' --out answer
```

The directory contains a binary geometry index and zero or more regular `.eqg` packets. Any handwriting or unfamiliar sign survives. The printed proposal indices can be used for editing with `edit notice-marks --index 0 --mark new.png --out revised-marks`. Position and size are retained and the replacement mark is drawn over any overlap. Deleting with `--erase` preserves pixels that another proposal still owns. A new packet reflects the edited page. For an image of the question, use `--kind image` and a path, or pack that image first and use `--kind stream` and the new directory. The reader also accepts `--kind tokens` and `--kind glyphs`. Answering requires the 8B language stack.

This preserves the decoded white-backed oriented RGB plane. It does not preserve file metadata, transparency, image compression, original spelling or a semantic decomposition. Pages with more than 32 million pixels or 524,288 fragments must be divided. Use a smaller input if any individual proposal exceeds a packet's byte bound.
