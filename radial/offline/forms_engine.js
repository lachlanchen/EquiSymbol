"use strict";

const FormEngine = (() => {
  const MAX = 320;
  function ensure(value, reason) {
    if (!value) throw new Error(reason);
  }
  function binary(s) {
    const raw = atob(s),
      b = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) b[i] = raw.charCodeAt(i);
    return b;
  }
  function key(cell) {
    ensure(cell instanceof Uint8Array && cell.length === 1024, "Expected a 32×32 ink cell");
    return String.fromCharCode(...cell);
  }
  function photoIndex(entries) {
    const byImage = new Map();
    for (const [i, ink] of entries) {
      ensure(Number.isSafeInteger(i) && i >= 0, "Invalid heading address");
      if (!ink.some((v) => v !== 0)) continue;
      const label = key(ink);
      if (byImage.has(label) && byImage.get(label) !== i) byImage.set(label, null);
      else byImage.set(label, i);
    }
    return (ink) => byImage.get(key(ink)) ?? null;
  }

  function distribution(values) {
    let hi = -Infinity;
    for (const v of values) if (v > hi) hi = v;
    let total = 0;
    for (const v of values) total += Math.exp(v - hi);
    const shift = Math.log(total);
    return Array.from(values, (v) => v - hi - shift);
  }

  function stopped(scores, check = false) {
    ensure(scores.length === 49 && scores.every(Number.isFinite), "Expected 49 finite position scores");
    const rows = Array.from({ length: 7 }, (_, j) => distribution(scores.slice(7 * j, 7 * j + 7)));
    let candidate = [],
      mass = -Infinity,
      prefix = [],
      sum = 0;
    for (let j = 0; j < 7; j++) {
      const total = sum + rows[j][6];
      if (total > mass) {
        candidate = prefix.slice();
        mass = total;
      }
      let pick = 0;
      for (let i = 1; i < 6; i++) if (rows[j][i] > rows[j][pick]) pick = i;
      prefix.push(pick);
      sum += rows[j][pick];
    }
    const early = new Set(candidate).size === candidate.length;
    if (early && !check) return { plan: candidate, early, mass };
    let best = null,
      maximum = -Infinity,
      count = 0;
    const stack = [];
    function visit(j, bits, base) {
      // Within equal length, traversal order breaks ties by the visible key.
      const score = base + rows[j][6];
      count++;
      if (score > maximum || (score === maximum && stack.length < best.length)) {
        maximum = score;
        best = stack.slice();
      }
      for (let i = 0; i < 6; i++)
        if (!(bits & (1 << i))) {
          stack.push(i);
          visit(j + 1, bits | (1 << i), base + rows[j][i]);
          stack.pop();
        }
    }
    visit(0, 0, 0);
    ensure(count === 1957, "Legal list count changed");
    if (early)
      ensure(mass === maximum && best.join() === candidate.join(), "Exact list certificate failed");
    return { plan: best, early, mass: maximum };
  }

  async function restore(spec) {
    const code = binary(spec.kernel);
    const { instance } = await WebAssembly.instantiate(code, {});
    const e = instance.exports,
      buf = e.memory.buffer;
    ensure(new Uint8Array(new Uint32Array([1]).buffer)[0] === 1, "Little endian host required");
    function init(ptr, data, n) {
      const u = binary(data);
      ensure(u.length === n, "Parameter length mismatch");
      new Uint8Array(buf, ptr, n).set(u);
    }
    init(e.weights(), spec.weights, 476098 * 4);
    init(e.position_table(), spec.position, 320 * 96 * 4);
    const plane = new Uint8Array(buf, e.cells(), MAX * 1024);
    const title = new Uint8Array(buf, e.headers(), 6 * 1024);
    function query(cells, headers, lookup, fields, check = false) {
      ensure(cells.length > 0 && cells.length <= MAX, "Expected 1 to 320 pictures");
      cells.forEach((x, i) => {
        ensure(x instanceof Uint8Array && x.length === 1024, "Invalid question ink");
        plane.set(x, 1024 * i);
      });
      const labels = headers.map(key);
      ensure(labels.length === 6 && new Set(labels).size === 6, "Six distinct pictured headers required");
      const order = Array.from(labels.keys()).sort(
        (a, b) => (labels[a] > labels[b]) - (labels[a] < labels[b]),
      );
      order.forEach((j, i) => title.set(headers[j], 1024 * i));
      const position = e.locate(cells.length);
      ensure(position >= 0 && position < cells.length, "Bad pointer");
      const values = new Float32Array(buf, e.scores(), cells.length).slice();
      ensure(values.every(Number.isFinite), "Nonfinite pointer");
      // No transcript passes this point. Projection uses the chosen cell only.
      const row = lookup(cells[position]);
      const slots = row === null ? Array(6).fill(null) : fields[row];
      ensure(slots?.length === 6, "Unknown slot assignment");
      let mask = 0;
      order.forEach((j, i) => {
        if (slots[j] != null) mask |= 1 << i;
      });
      ensure(e.compose(mask) === 0, "Bad order scores");
      const logits = new Float32Array(buf, e.output(), 49).slice();
      const s = stopped(logits, check);
      const plan = s.plan.map((i) => order[i]);
      return {
        position,
        row,
        plan,
        early: s.early,
        mass: s.mass,
        chosen: cells[position],
        items: row === null ? [] : plan.map((i) => slots[i]),
        pointer: values,
        logits,
      };
    }
    return { query, bytes: buf.byteLength };
  }
  return { restore, binary, key, photoIndex, stopped, distribution, MAX };
})();
if (typeof module !== "undefined" && module.exports) module.exports = FormEngine;
