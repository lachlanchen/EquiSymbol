// A second reading of uncertain *measured* marks only. Never consult a
// character name, text similarity, or the subject selected by the atlas.
const OpticalCheck = (() => {
  "use strict";
  const dim = 64,
    capacity = 28533,
    verifyBytes = 18 << 20,
    servingBytes = 10 << 20;
  const demand = (x, m) => {
    if (!x) throw Error(m);
  };
  const equal = (a, b) =>
    a.length === b.length && a.every((x, j) => x === b[j]);
  const checkImage = (g) =>
    demand(
      g &&
        Number.isInteger(g.width) &&
        Number.isInteger(g.height) &&
        g.width > 0 &&
        g.height > 0 &&
        g.width <= 4096 &&
        g.height <= 4096 &&
        g.width * g.height <= 1048576 &&
        (g.rgba instanceof Uint8Array || g.rgba instanceof Uint8ClampedArray) &&
        g.rgba.length === g.width * g.height * 4,
      "Invalid visual crop",
    );
  // Stable maximum: a tie does not replace the initial prediction.
  const winner = (index, count, value) => ({
    index,
    ties: count,
    slot: count === 1 ? index + 1 : null,
    value,
  });
  const uncertain = (g) =>
    g.slot !== 0 && (g.slot === null || g.confidence < 0.9 || g.errors === 2);
  function standard(alphabet, slot) {
    demand(
      Number.isInteger(slot) && slot >= 1 && slot <= capacity,
      "Bad visual address",
    );
    demand(
      alphabet instanceof Uint8Array && alphabet.length >= slot * 256,
      "Short alphabet",
    );
    const offset = (slot - 1) * 256,
      rgba = new Uint8Array(4096);
    for (let i = 0; i < 1024; i++) {
      const c = 85 * ((alphabet[offset + (i >> 2)] >> (6 - 2 * (i & 3))) & 3);
      rgba[4 * i] = rgba[4 * i + 1] = rgba[4 * i + 2] = c;
      rgba[4 * i + 3] = 255;
    }
    return { width: 32, height: 32, rgba };
  }

  async function system(files, atlas, size = capacity) {
    const { wasm, weights, descriptors, scales } = files;
    demand(
      Number.isInteger(size) &&
        size > 0 &&
        size <= capacity &&
        atlas instanceof Uint8Array &&
        atlas.length >= size * 256,
      "Wrong press",
    );
    demand(
      weights instanceof Uint8Array && weights.length === 497920,
      "Wrong relation camera",
    );
    const {
      instance: { exports: e },
    } = await WebAssembly.instantiate(wasm, {});
    const memory = e.memory.buffer,
      verify = typeof e.exhaustive === "function";
    demand(
      memory.byteLength === (verify ? verifyBytes : servingBytes),
      "Unexpected memory",
    );
    new Uint8Array(memory, e.data(0), weights.length).set(weights);
    const crop = new Uint8Array(memory, e.data(1), 4 * 1048576),
      ink = new Uint8Array(memory, e.data(2), 1024);
    const vector = new Float32Array(memory, e.data(3), dim),
      query = new Float32Array(memory, e.data(4), dim);
    const keys = new Uint8Array(memory, e.data(5), dim * size),
      shifts = new Uint8Array(memory, e.data(6), size);
    const status = new Int32Array(memory, e.data(7), 10),
      values = new Float64Array(memory, e.data(8), 4);
    const full = verify
      ? new Float32Array(memory, e.dense(), dim * size)
      : null;
    const cache = new Map();
    let ready = false,
      denseReady = false;
    if (descriptors || scales) {
      demand(
        descriptors?.length === keys.length && scales?.length === shifts.length,
        "Incomplete visual register",
      );
      keys.set(descriptors);
      shifts.set(scales);
      ready = !!e.validate(size);
      demand(ready, "Invalid scales");
    }
    function make(i) {
      crop.set(atlas.subarray(i * 256, i * 256 + 256));
      demand(e.observe(0, 0) === 1, "Empty reference picture");
    }
    // Only the builder and the exhaustive test have a full table.
    function compile(visitor = null) {
      demand(verify, "Full bank generation unavailable in this build");
      for (let i = 0; i < size; i++) {
        make(i);
        full.set(vector, i * dim);
        if (visitor) visitor(i, ink, vector);
        demand(e.make_code(i) >= 6, "Invalid descriptor");
      }
      if (descriptors)
        demand(
          equal(keys, descriptors) && equal(shifts, scales),
          "Register and pictures differ",
        );
      denseReady = ready = !!e.validate(size);
      demand(ready, "Unexpected scale");
      return { descriptors: keys.slice(), scales: shifts.slice() };
    }
    function observe(g) {
      checkImage(g);
      crop.set(g.rgba);
      const z = e.observe(g.width, g.height);
      demand(z >= 0, "Invalid glyph camera observation");
      if (z === 1) query.set(vector);
      return z === 1;
    }
    function restore(i) {
      const old = cache.get(i);
      if (old) {
        cache.delete(i);
        cache.set(i, old);
        vector.set(old);
        return false;
      }
      make(i);
      if (cache.size >= 512) cache.delete(cache.keys().next().value);
      cache.set(i, vector.slice());
      return true;
    }
    function certify() {
      demand(ready, "Missing descriptor bank");
      const possible = e.seek();
      demand(possible > 0 && possible <= size, "Bad interval scan");
      const approximate = winner(status[2], status[3], values[1]);
      let checked = 0,
        encoded = 0;
      for (;;) {
        const j = e.next_key();
        if (j === -1) break;
        demand(j >= 0 && j < size, "Unknown candidate");
        if (restore(j)) encoded++;
        demand(e.include_key(j) === 1, "Recalculated key left its interval");
        checked++;
      }
      demand(
        checked > 0 && checked <= possible && status[1] > 0,
        "Unresolved winner",
      );
      return {
        approximate,
        certified: winner(status[0], status[1], values[0]),
        possible,
        checked,
        encoded,
      };
    }
    function exhaustive(audit) {
      demand(verify && denseReady, "Full descriptors are unavailable");
      demand(e.exhaustive(audit ? 1 : 0) === 0, "Exhaustive check failed");
      return winner(status[0], status[1], values[0]);
    }
    function read(g, mode) {
      demand(
        mode === "certified" || mode === "all" || mode === "exhaustive",
        "Unknown optical pass",
      );
      if (!observe(g)) return null;
      if (mode === "exhaustive") return { exhaustive: exhaustive(false) };
      const r = certify();
      if (mode === "all") {
        const best = exhaustive(true);
        demand(
          best.index === r.certified.index &&
            best.ties === r.certified.ties &&
            best.value === r.certified.value,
          "Wrong exact search",
        );
        r.exhaustive = best;
        r.minimumSlack = values[3];
      }
      return r;
    }
    function refine(report, mode = "certified") {
      demand(
        report?.route === "learned" && ["lines", "flat"].includes(report.view),
        "Use measured printed lines",
      );
      const cells = report.cells.slice(),
        hits = [],
        diff = [];
      let total = 0,
        requested = 0,
        empty = 0;
      for (const h of report.hits) {
        let reply = null;
        const review = uncertain(h);
        if (review) {
          requested++;
          reply = read(h.original, mode);
          if (!reply) empty++;
        }
        const chosen = reply?.[mode === "all" ? "certified" : mode] ?? null;
        const slot = chosen?.slot ?? h.slot;
        const o = { ...h, slot, initial: h.slot, review, reply };
        if (slot !== h.slot) {
          cells[h.position] = standard(atlas, slot);
          total++;
          diff.push(h.position);
        }
        hits.push(o);
      }
      return {
        ...report,
        hits,
        cells,
        review: { mode, total, requested, empty, diff },
      };
    }
    function measure(g) {
      const ok = observe(g);
      return { mask: ink.slice(), vector: ok ? query.slice() : null };
    }
    return Object.freeze({
      refine,
      read,
      measure,
      clear: () => cache.clear(),
      compile,
    });
  }
  return Object.freeze({ system, uncertain, standard });
})();
