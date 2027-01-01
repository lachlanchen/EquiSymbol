// Shared deskew-free scanner. Retain even a line with no proposed names.
function scanPrint(kernel, spec) {
  const { plane, rows, resize, align } = paperScanner(kernel, spec);
  function separator({ L, w }, prev, next) {
    let best = 256,
      x = Math.max(0, next[0] - 1),
      y = next[1];
    const lo = Math.min(prev[3], next[1]) * w,
      hi = Math.max(prev[3], next[1]) * w;
    for (let i = lo; i < hi; i++)
      if (L[i] < best) {
        best = L[i];
        x = i % w;
        y = Math.floor(i / w);
        if (!best) break;
      }
    return [x, y, x + 1, y + 1, 0, 1];
  }
  function read(image, limit, progress = () => {}) {
    const p = plane(image),
      lines = rows(p);
    const cuts = [];
    let i = 0;
    for (const rect of lines) {
      progress(++i, lines.length);
      const { width, buffer } = resize(p, rect);
      const labels = kernel.photograph(buffer);
      const c = align(p, rect, labels, width);
      if (!c.length) c.push([...rect, 95, 0]);
      if (cuts.length) {
        const prev = cuts.at(-1);
        // Preserve the original cut at a line end. Add one separator
        // only across likely Latin words. Do not turn a column of Han
        // into a sequence of one-word paragraphs.
        const left = cuts
            .slice(-24)
            .map((x) => spec.alphabet[x[4]])
            .join(""),
          right = c
            .slice(0, 24)
            .map((x) => spec.alphabet[x[4]])
            .join("");
        if (
          prev[4] &&
          c[0][4] &&
          !left.endsWith("-") &&
          !/\p{Script=Han}/u.test(left + right)
        )
          cuts.push(separator(p, prev, c[0]));
      }
      cuts.push(...c);
      if (cuts.length > limit + 1)
        throw Error(
          "More than " + limit + " glyphs. Select a shorter passage.",
        );
    }
    if (!cuts.length || cuts.length > limit || cuts[0][5] || cuts.at(-1)[5])
      throw Error("Choose one clear column of print.");
    return { cuts, keys: cuts.map((x) => x[4]), lines: lines.length };
  }
  return read;
}
