"use strict";
// Transmit a picture address and a stopped list between endpoints sharing
// the original page. Sorting the keys makes their storage order immaterial.
const FormLink = (() => {
  const pop = Uint8Array.from({ length: 256 }, (_, n) => {
    let c = 0;
    while (n) {
      n &= n - 1;
      c++;
    }
    return c;
  });
  const qr = new Set(Array.from({ length: 18 }, (_, i) => ((i + 1) * (i + 1)) % 19));
  function fail(ok, msg) {
    if (!ok) throw new Error(msg);
  }
  const subjects = Array.from({ length: 320 }, (_, i) => {
    const row = new Uint8Array(40),
      a = i >> 4;
    for (let j = 1; j < 320; j++) {
      const b = j >> 4;
      const flip = Number(Boolean(a && b && !qr.has((b - a + 19) % 19)));
      if (flip ^ (pop[i & j & 15] & 1)) row[(j - 1) >> 3] |= 1 << ((j - 1) & 7);
    }
    return row;
  });
  const actions = Array.from({ length: 7 }, (_, i) => {
    let z = 0;
    for (let k = 1; k <= 7; k++) z |= (pop[(i + 1) & k] & 1) << (k - 1);
    return z;
  });
  const near = Array.from({ length: 128 }, (_, v) => {
    for (let i = 0; i < 7; i++) {
      const d = pop[v ^ actions[i]];
      if (d <= 1) return [i, d];
    }
    return null;
  });
  function readPosition(p) {
    for (let i = 0; i < 320; i++) {
      const row = subjects[i];
      let s = pop[(p[39] & 127) ^ row[39]];
      for (let j = 0; j < 39 && s <= 79; j++) s += pop[p[j] ^ row[j]];
      if (s <= 79) return [i, s];
    }
    throw new Error("Uncorrectable position");
  }
  function make(headers) {
    fail(
      headers.length === 6 &&
        headers.every((x) => x instanceof Uint8Array && x.length === 1024 && x.some((t) => t)),
      "Need six keys",
    );
    const keys = headers.map((x) => String.fromCharCode(...x));
    fail(new Set(keys).size === 6, "Indistinguishable fields");
    const order = [0, 1, 2, 3, 4, 5].sort((a, b) => (keys[a] < keys[b] ? -1 : 1)),
      rank = keys.map((_, j) => order.indexOf(j));
    let cached = null,
      last = null;
    function encode(position, plan) {
      fail(Number.isInteger(position) && position >= 0 && position < 320, "Invalid position");
      fail(
        plan.length <= 6 &&
          new Set(plan).size === plan.length &&
          plan.every((i) => Number.isInteger(i) && i >= 0 && i < 6),
        "Invalid list",
      );
      const p = new Uint8Array(46);
      p.set(subjects[position]);
      for (let k = 0; k < 7; k++) {
        const v = actions[k < plan.length ? rank[plan[k]] : 6],
          idx = 319 + 7 * k,
          j = idx >> 3,
          r = idx & 7;
        p[j] |= v << r;
        if (r > 1) p[j + 1] |= v >> (8 - r);
      }
      return p;
    }
    function decode(p, n) {
      fail(
        p instanceof Uint8Array && p.length === 46 && Number.isInteger(n) && n > 0 && n <= 320,
        "Invalid frame",
      );
      let same = Boolean(cached) && cached[39] === (p[39] & 127);
      for (let j = 0; j < 39 && same; j++) same = cached[j] === p[j];
      if (!same) {
        last = readPosition(p);
        cached = new Uint8Array(p.subarray(0, 40));
        cached[39] &= 127;
      }
      const [position, d] = last;
      fail(position < n, "Outside the question");
      const plan = [],
        errors = [d];
      let seen = 0,
        stop = false;
      for (let k = 0; k < 7; k++) {
        const idx = 319 + 7 * k,
          j = idx >> 3,
          r = idx & 7;
        const v = ((p[j] >> r) | ((j === 45 ? 0 : p[j + 1]) << (8 - r))) & 127;
        const entry = near[v];
        fail(entry, "Uncorrectable field");
        const [z, d] = entry;
        errors.push(d);
        if (z === 6) stop = true;
        else {
          fail(!stop && !(seen & (1 << z)), "Noncanonical list");
          seen |= 1 << z;
          plan.push(order[z]);
        }
      }
      fail(stop, "Missing stop");
      return { position, plan, errors };
    }
    return Object.freeze({ encode, decode });
  }
  return Object.freeze({ make });
})();
if (typeof module !== "undefined") module.exports = FormLink;
