/* The two letter cases are paired only at restore and at explicit text input.
   All decisions use the supplied RGBA arrays, including unlabelled sheets. */
async function printPalette(table, first, read, body, raw) {
  const other = await read(table.tiles);
  if (other.length !== 1024 * first.size) throw new Error("Wrong second print");
  const primary = new Map(),
    alternate = new Map(),
    targets = new Map();
  const key = FormEngine.key;
  const inkFor = new Map();
  const ineligible = new WeakSet();
  let i = 0;
  for (const [s, serif] of first) {
    const base = key(serif);
    primary.set(base, serif);
    const sans = other.subarray(1024 * i, 1024 * (i + 1));
    i++;
    // A missing rendering is indicated by using its primary at composition.
    alternate.set(s, sans);
    const seen = key(sans);
    if (!targets.has(seen)) targets.set(seen, base);
    else if (targets.get(seen) !== base) targets.set(seen, null);
  }
  for (const [right, left] of targets)
    if (left !== null && !primary.has(right)) inkFor.set(right, primary.get(left));
  if (primary.size !== table.distinct || inkFor.size !== table.changes)
    throw new Error("Ambiguous or altered alphabet");
  function eligible(g) {
    if (g.width !== 32 || g.height !== 32 || g.rgba.length !== 4096) return false;
    const a = g.rgba;
    for (let i = 0; i < 4096; i += 4)
      if (a[i] !== a[i + 1] || a[i] !== a[i + 2] || a[i + 3] !== 255) return false;
    return true;
  }
  function canonical(g) {
    const t = raw(g);
    if (!eligible(g)) {
      ineligible.add(t);
      return t;
    }
    return inkFor.get(key(t)) || t;
  }
  function typeset(text, form, original) {
    if (form === "serif") return original;
    const names = Array.from(text);
    return original.map((g, i) => {
      const other = form === "sans" || (form === "alternating" && i % 2 === 0);
      const paint = other && alternate.get(names[i]);
      if (!paint) return g;
      return { ...body(paint), label: names[i] };
    });
  }
  function compare(g) {
    if (!eligible(g)) return null;
    const t = inkFor.get(key(raw(g)));
    return t ? body(t) : null;
  }
  return Object.freeze({
    canonical,
    compare,
    typeset,
    checked: (fn) => (t) => (ineligible.has(t) ? null : fn(t)),
  });
}
