// A single-document writer. The host maintains a byte-exact cell cache.
// Inputs can change before any step. Only three picture summaries and
// a width, or one structural event, enter the next decoder step.
const PenEngine = (() => {
  "use strict";
  function check(x, why) {
    if (!x) throw new Error(why);
  }
  const vocab = ["draw", "lift", "halt", "find", "break"];
  async function unpack(spec) {
    check(
      spec.format === "equisymbol-browser-writer/1" &&
        spec.bytes < 48 * 1024 * 1024,
      "Unsupported release",
    );
    const data = atob(spec.payload),
      bytes = new Uint8Array(data.length);
    for (let j = 0; j < bytes.length; j++) bytes[j] = data.charCodeAt(j);
    const stream = new Blob([bytes])
      .stream()
      .pipeThrough(new DecompressionStream("gzip"));
    const raw = new Uint8Array(await new Response(stream).arrayBuffer());
    check(raw.length === spec.bytes, "Incomplete model");
    if (globalThis.crypto?.subtle) {
      const sha = await crypto.subtle.digest("SHA-256", raw);
      const actual = Array.from(new Uint8Array(sha), (x) =>
        x.toString(16).padStart(2, "0"),
      ).join("");
      check(actual === spec.sha256, "The model bytes changed");
    }
    const files = Object.create(null);
    let j = 0;
    for (const f of spec.files) {
      check(
        Number.isSafeInteger(f.size) && f.size > 0 && !(f.key in files),
        "Bad model inventory",
      );
      files[f.key] = raw.subarray(j, j + f.size);
      j += f.size;
    }
    check(j === raw.length, "Bad model payload");
    return files;
  }
  function slotId(g) {
    let n = (g.width * 65537 + g.height) >>> 0;
    for (const byte of g.rgba) n = Math.imul(n ^ byte, 16777619);
    return n;
  }
  function lru(eye) {
    const slots = new Map();
    let hits = 0,
      misses = 0,
      budget = 0;
    function erase(k) {
      budget -= slots.get(k).bytes;
      slots.delete(k);
    }
    function measure(g) {
      const k = slotId(PenInput.valid(g)),
        old = slots.get(k);
      if (old) {
        erase(k);
        if (
          old.w === g.width &&
          old.h === g.height &&
          old.rgba.every((v, i) => v === g.rgba[i])
        ) {
          hits++;
          slots.set(k, old);
          budget += old.bytes;
          return old.value;
        }
      }
      misses++;
      const { tight, coarse } = PenInput.views(g);
      const value = { detail: eye(tight), coarse };
      const bytes = g.rgba.length + 768;
      while (budget + bytes > 12 * 1024 * 1024 || slots.size >= 2048)
        erase(slots.keys().next().value);
      slots.set(k, {
        w: g.width,
        h: g.height,
        rgba: new Uint8Array(g.rgba),
        value,
        bytes,
      });
      budget += bytes;
      return value;
    }
    return {
      measure,
      stats: () => ({ hits, misses, bytes: budget }),
      empty() {
        slots.clear();
        hits = misses = budget = 0;
      },
    };
  }
  async function load(files) {
    const env = {
      exp: Math.exp,
      expf: Math.exp,
      log: Math.log,
      logf: Math.log,
      log2f: Math.log2,
    };
    const {
      instance: { exports: e },
    } = await WebAssembly.instantiate(files.wasm, { env });
    const memory = e.memory.buffer;
    check(
      files.weights.length === 20098500 &&
        memory.byteLength === 48 * 1024 * 1024,
      "Unexpected writer layout",
    );
    new Uint8Array(memory, e.view(0), files.weights.length).set(files.weights);
    const crop = new Uint8Array(memory, e.view(1), 48 * 48);
    const detail = new Float32Array(memory, e.view(2), 128);
    const roles = new Int32Array(memory, e.view(3), 1024);
    const optical = new Float32Array(memory, e.view(4), 1024 * 384);
    const summary = new Float32Array(memory, e.view(5), 768);
    const logits = new Float32Array(memory, e.view(6), 5);
    const press = PenInput.letters(files);
    const shelf = lru((tight) => {
      crop.set(tight);
      e.eye();
      check(detail.every(Number.isFinite), "Nonfinite observation");
      return detail.slice();
    });
    function select(x) {
      if (typeof x === "string") return press.text(x);
      if (Array.isArray(x)) return x.map(PenInput.valid);
      if (x?.tokens) return press.tokens(x.tokens);
      if (x?.pieces) return press.pieces(x.pieces);
      return [PenInput.valid(x)];
    }
    function view(parts) {
      let cells = [],
        area = 0;
      for (const p of parts) {
        const group = select(p);
        check(
          group.length > 0 && group.length + cells.length <= 1024,
          "Expected one to 1,024 input cells",
        );
        for (const g of group) {
          area += g.width * g.height;
          check(area <= 8000000, "Keep the input under eight megapixels");
          cells.push(g);
        }
      }
      return cells;
    }
    function page(q, s) {
      const question = view([q]);
      const source = s == null ? null : view([s]);
      const row = [2, 3, ...question, 1];
      if (source) row.push(5, ...source, 1);
      row.push(4);
      check(
        row.length <= 1024,
        "Shorten the question or the source to fit 1,024 positions including turn markers",
      );
      const pictures = [];
      for (let i = 0; i < row.length; i++) {
        const x = row[i],
          k = i * 384;
        if (typeof x === "number") {
          roles[i] = x;
          optical.fill(0, k, k + 384);
        } else {
          const m = shelf.measure(x);
          pictures[i] = m.coarse;
          roles[i] = 0;
          optical.set(m.detail, k);
          for (let j = 0; j < 256; j++)
            optical[k + 128 + j] = m.coarse[j] / 255;
        }
      }
      check(e.page(row.length) === 1, "Page was rejected");
      return { row, pictures, question, source };
    }
    function feed(raw) {
      const w = raw.length;
      check(w > 0 && w <= 4096, "Unsupported prefix width");
      summary.fill(0);
      for (const r of raw)
        for (let j = 0; j < 256; j++) summary[256 + j] += r[j];
      for (let j = 0; j < 256; j++) {
        summary[j] = raw[0][j] / 255;
        summary[256 + j] = Math.fround(summary[256 + j] / w) / 255;
        summary[512 + j] = raw[w - 1][j] / 255;
      }
      return [0, w];
    }
    function resume(block) {
      if (block.action === "find" || block.action === "break")
        return [vocab.indexOf(block.action), 0];
      check(
        ["draw", "lift", "ink"].includes(block.action) &&
          Array.isArray(block.cells) &&
          block.cells.length >= 1 &&
          block.cells.length <= 4096,
        "Expected a complete visual prefix",
      );
      if (block.action === "draw") {
        check(
          block.cells.length === 1,
          "Expected a single picture for a drawing",
        );
        return feed([PenInput.stamp(block.cells[0])]);
      }
      return feed(block.cells.map((g) => PenInput.views(g).coarse));
    }
    // No user code runs between the start and end of a step. A worker may
    // receive copies of progress, and the prefix is always a visible stream.
    let busy = false;
    function generate(
      input,
      {
        source = null,
        maximum = 192,
        history = [],
        inspect = false,
        progress = null,
      } = {},
    ) {
      check(!busy, "One request per writer");
      check(
        Number.isInteger(maximum) &&
          maximum > 0 &&
          Array.isArray(history) &&
          maximum + history.length <= 256,
        "Use at most 256 decisions including the visual prefix",
      );
      check(
        history.reduce((n, b) => n + (b?.cells?.length || 0), 0) <= 4096,
        "Prefix exceeds 4,096 cells",
      );
      busy = true;
      try {
        const now = performance.now();
        const { row, pictures, question } = page(input, source);
        const encoded = performance.now();
        let stop = "limit",
          previous = [1, 0],
          size = 0,
          events = [],
          first = null;
        let probe = inspect
          ? {
              roles: roles.slice(0, row.length),
              pixels: optical.slice(0, row.length * 384),
              features: new Float32Array(
                memory,
                e.view(7),
                row.length * 256,
              ).slice(),
              states: [],
            }
          : undefined;
        for (const block of history) {
          check(e.step(...previous) >= 0, "Invalid visible prefix");
          previous = resume(block);
        }
        for (let i = 0; i < maximum; i++) {
          const kind = e.step(...previous);
          check(kind >= 0, "Invalid decision");
          if (first === null) first = performance.now();
          if (inspect)
            probe.states.push(new Float32Array(memory, e.view(8), 160).slice());
          const item = {
            action: vocab[kind],
            cells: [],
            logits: Array.from(logits),
          };
          if (kind === 0) {
            const k = e.info(2);
            item.cells = [press.draw(k)];
            item.groups = e.info(3);
            previous = feed([PenInput.stamp(item.cells[0])]);
          } else if (kind === 1) {
            const begin = e.info(0),
              end = e.info(1);
            check(
              begin >= 0 && end >= begin && end < row.length,
              "Invalid lift",
            );
            item.starts = e.info(4);
            item.cells = row.slice(begin, end + 1).map(PenInput.valid);
            item.begin = begin;
            item.end = end;
            const origin = begin <= question.length + 1 ? "question" : "source";
            const offset = origin === "question" ? 2 : question.length + 4;
            item.origin = {
              section: origin,
              first: begin - offset,
              stop: end - offset + 1,
            };
            previous = feed(pictures.slice(begin, end + 1));
          } else previous = [kind, 0];
          if (size + item.cells.length > 4096) {
            stop = "width";
            break;
          }
          size += item.cells.length;
          events.push(item);
          if (progress) progress(structuredClone(item));
          if (kind === 2) {
            stop = "eos";
            break;
          }
        }
        const elapsed = performance.now() - now;
        return {
          events,
          stop,
          size,
          probe,
          ms: { page: encoded - now, first: first - now, total: elapsed },
          cache: shelf.stats(),
        };
      } finally {
        busy = false;
      }
    }
    function read(result) {
      const cells = result.events.flatMap((e) => e.cells.map(press.name));
      const complete = cells.every((c) => c.ids !== null);
      return {
        cells,
        text: complete ? cells.map((c) => c.value).join("") : null,
        ids: complete ? cells.flatMap((c) => c.ids) : null,
      };
    }
    return Object.freeze({
      generate,
      read,
      view,
      clear: shelf.empty,
      observe(g) {
        const { coarse, detail } = shelf.measure(g);
        return { coarse: coarse.slice(), detail: detail.slice() };
      },
    });
  }
  return Object.freeze({ unpack, load });
})();
if (typeof module !== "undefined") module.exports = PenEngine;
