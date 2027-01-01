// Estimate the displacement over the page width. Delta is in rows, not degrees.
// Use alternate columns for proposing and confirming. No learned text scores
// and no access to a second picture or the question.
function alignRows(p) {
  const { w, h, L, cut } = p;
  const radius = Math.floor((w - 1) * 0.16);
  const quiet = { d: 0 };
  if (w < 56 || h < 10 || w > 12288 || h > 20000) return quiet;
  // Thin both disjoint sets over the whole page. A compact list also bounds
  // search cost in regions of dense background noise.
  const count = [0, 0];
  for (let k = 0; k < L.length; ) {
    for (let x = 0; x < w; x++, k++) if (L[k] >= cut) count[x & 1]++;
  }
  if (Math.min(...count) < 48) return quiet;
  const take = count.map((n) => Math.min(n, 32768));
  const pairs = take.map((n) => [new Int32Array(n), new Int32Array(n)]);
  const acc = count.map((k) => Math.floor(k / 2)),
    at = [0, 0];
  for (let y = 0, i = 0; y < h; y++) {
    for (let x = 0; x < w; x++, i++) {
      if (L[i] < cut) continue;
      const g = x & 1;
      acc[g] += take[g];
      if (acc[g] >= count[g]) {
        acc[g] -= count[g];
        const j = at[g]++;
        pairs[g][0][j] = x;
        pairs[g][1][j] = y;
      }
    }
  }
  // Exact integer shifts in the score and the scan. Sum adjacent bins to
  // reduce the effect of baseline quantisation.
  const bins = new Int32Array(h + 2 * radius + 2);
  function energy(g, d) {
    const [xs, ys] = pairs[g];
    bins.fill(0);
    for (let i = 0; i < xs.length; i++) {
      bins[ys[i] + radius + 1 + Math.round((xs[i] * d) / (w - 1))]++;
    }
    let e = 0;
    for (let i = 1; i < bins.length; i++) {
      const z = bins[i] + bins[i - 1];
      e += z * z;
    }
    return e;
  }
  const stride = Math.max(1, Math.round(w / 280));
  const seen = new Set(),
    board = [];
  function test(d) {
    if (Math.abs(d) > radius || seen.has(d)) return;
    seen.add(d);
    board.push({ d, c: energy(0, d) });
  }
  const compare = (a, b) =>
    b.c - a.c || Math.abs(a.d) - Math.abs(b.d) || a.d - b.d;
  test(0);
  const before = board[0].c;
  for (let d = stride; d <= radius; d += stride) {
    test(d);
    test(-d);
  }
  test(radius);
  test(-radius);
  board.sort(compare);
  // Refine the best three coarse samples at full one-row resolution.
  for (const { d } of board.slice(0, 3)) {
    for (let delta = 1; delta < stride; delta++) {
      test(d + delta);
      test(d - delta);
    }
  }
  board.sort(compare);
  const top = board[0];
  const a = top.c / before,
    b = energy(1, top.d) / energy(1, 0);
  const d =
    Math.abs(top.d) >= 3 &&
    Math.min(a, b) >= 1.045 &&
    w * (h + Math.abs(top.d)) <= 20e6
      ? top.d
      : 0;
  return { d, best: top.d, train: a, confirm: b, tried: seen.size, n: take };
}

function shiftAt(d, w, x) {
  return Math.round((x * d) / (w - 1)) - Math.min(0, d);
}

// L is ink coverage against the scanner's own background. This is lossless
// even for the first and last lines. The output file never quotes from L.
function liftPaper(p, d) {
  if (!d) return p;
  const { w, h, L } = p,
    height = h + Math.abs(d);
  if (!Number.isInteger(d) || Math.abs(d) > w * 0.17 || w * height > 20e6)
    throw Error("Choose a smaller image.");
  const next = new Uint8Array(w * height);
  const offsets = new Int32Array(w);
  for (let x = 0; x < w; x++) offsets[x] = w * shiftAt(d, w, x);
  for (let y = 0, k = 0; y < h; y++) {
    for (let x = 0; x < w; x++, k++) next[k + offsets[x]] = L[k];
  }
  return { ...p, h: height, L: next };
}

// A separator can fall in the padded part of a column. Anchor it to the
// nearest genuine pixel and report this fact explicitly.
function restoreBox(cut, d, w, h) {
  if (!d) return cut;
  const [left, top, right, bottom, key, separator] = cut;
  const a = shiftAt(d, w, left),
    b = shiftAt(d, w, right - 1);
  let first = Math.max(0, top - Math.max(a, b)),
    end = Math.min(h, bottom - Math.min(a, b));
  if (first >= end) {
    if (!separator) throw Error("Choose a crop covering only the text.");
    first = Math.min(h - 1, Math.max(0, first));
    end = first + 1;
    return [left, first, right, end, key, separator, 1];
  }
  return [left, first, right, end, key, separator];
}
