// Installed inside restore(). Projection names and labels never enter this function.
const predictionBytes = decode(bundle.head);
require(predictionBytes.length === 16736 * 4 &&
  (await sha(predictionBytes)) === bundle.head_sha256, "Damaged prediction layer");
new Uint8Array(memory, api.hook(0), predictionBytes.length).set(predictionBytes);
const coverFlags = new Uint8Array(memory, api.hook(1), Max);
const whiteCell = { width: 1, height: 1, rgba: Uint8Array.of(255, 255, 255, 255) };
function scan(qCells, pCells, hidden, erased) {
  // Suppress *before* hashing, scaling or checking for matches. This
  // also works for a completely absent (null) glyph at a covered site.
  const { ink, ids, q } = observe(
    erased ? qCells.map(() => whiteCell) : qCells,
    hidden ? pCells.map((c, i) => (hidden.has(i) ? whiteCell : c)) : pCells,
  );
  const k = ink.length / Area,
    n = ids.length;
  order.set(ids);
  layout(ids, q, features);
  if (hidden || erased) for (let i = 0; i < n; i++) features.fill(0, i * 18 + 8, i * 18 + 18);
  for (let i = 0; i < ink.length; i++) visuals[i] = levels[ink[i]];
  coverFlags.fill(0);
  if (hidden) for (let j of hidden) coverFlags[j] = 1;
  require(api.scan(k, n, q, hidden ? 2 : 1) === 1, "Invalid visual context");
  return logits.slice(0, 64 * (n - q));
}
function inspect(question, page, positions, reveal = false) {
  const holes = new Set(positions);
  require(Array.isArray(question) &&
    Array.isArray(page) &&
    positions.length === holes.size &&
    holes.size > 0 &&
    question.length > 0 &&
    question.length + page.length <= Max &&
    [...holes].every(
      (i) => Number.isInteger(i) && i >= 0 && i < page.length,
    ), "Use distinct passage addresses within one reading");
  const estimated = scan(question, page, holes, false);
  const absent = scan(question, page, holes, true);
  let intact = null,
    blank = null;
  if (reveal) {
    intact = scan(question, page, null, false);
    blank = scan(question, page, null, true);
  }
  return Array.from(holes, (i) => {
    const start = i * 64;
    const a = estimated.slice(start, start + 64),
      b = absent.slice(start, start + 64);
    const difference = a.map((v, k) => v - b[k]);
    const row = { i, predicted: a, erased: b, difference };
    if (reveal) {
      const r = intact.slice(start, start + 64).map((v, k) => v - blank[start + k]);
      const dot = (v, w) => v.reduce((z, x, k) => z + x * w[k], 0);
      const scale = (v) => Math.max(1e-6, Math.sqrt(dot(v, v)));
      Object.assign(row, { revealed: r, cosine: dot(a, r) / (scale(a) * scale(r)) });
    }
    return row;
  });
}
