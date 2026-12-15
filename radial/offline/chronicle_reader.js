/* Reading and transport. The visual decisions end before the catalogue
   supplies a title, language, drawing or explanatory field. */
const ChronicleReader = (() => {
  "use strict";
  const { binary: unbase } = FormEngine;
  const { sha } = PocketEngine;
  function check(flag, text) {
    if (!flag) throw new Error(text);
  }
  async function unpack(spec) {
    const bytes = unbase(spec.data);
    const frame = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    const tensor = new Uint8Array(await new Response(frame).arrayBuffer());
    check(tensor.length === spec.bytes && (await sha(tensor)) === spec.sha, "Damaged picture library");
    return tensor;
  }
  function body(ink) {
    const page = PocketFrame.rgba(32, 32);
    for (let j = 0; j < 1024; j++) {
      const x = 255 - ink[j];
      page.rgba.fill(x, 4 * j, 4 * j + 3);
    }
    return page;
  }
  function cellInk(cell) {
    const { width: w, height: h, rgba } = cell;
    check(
      Number.isSafeInteger(w) &&
        Number.isSafeInteger(h) &&
        w > 0 &&
        h > 0 &&
        w <= 128 &&
        h <= 128 &&
        rgba.length === w * h * 4,
      "Require one original mark",
    );
    // Retain original bytes. Only the reader's view is standardized.
    let src = rgba;
    if (w !== 32 || h !== 32) {
      const stage = document.createElement("canvas");
      stage.width = stage.height = 32;
      const ctx = stage.getContext("2d");
      ctx.imageSmoothingQuality = "high";
      ctx.fillStyle = "white";
      ctx.fillRect(0, 0, 32, 32);
      const r = 32 / Math.max(w, h);
      const a = Math.max(1, Math.round(w * r)),
        b = Math.max(1, Math.round(h * r));
      ctx.drawImage(PocketInput.canvas(cell), Math.round((32 - a) / 2), Math.round((32 - b) / 2), a, b);
      src = ctx.getImageData(0, 0, 32, 32).data;
    }
    const v = new Uint8Array(1024);
    for (let i = 0, k = 0; i < 1024; i++, k += 4) {
      const gray = (19595 * src[k] + 38470 * src[k + 1] + 7471 * src[k + 2] + 32768) >> 16;
      v[i] = 255 - Math.floor((gray * src[k + 3] + 255 * (255 - src[k + 3]) + 127) / 255);
    }
    return v;
  }
  function localFace(c) {
    const x = document.createElement("canvas");
    x.width = x.height = 32;
    const ctx = x.getContext("2d");
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, 32, 32);
    ctx.fillStyle = "black";
    ctx.font = '26px "Noto Serif CJK SC",serif';
    const a = ctx.measureText(c);
    ctx.fillText(
      c,
      16 + (a.actualBoundingBoxLeft - a.actualBoundingBoxRight) / 2,
      16 + (a.actualBoundingBoxAscent - a.actualBoundingBoxDescent) / 2,
      31,
    );
    return PocketInput.image(x);
  }
  function printable(chars, tiles) {
    const dictionary = new Map(Array.from(chars, (s, i) => [s, tiles.subarray(i * 1024, (i + 1) * 1024)]));
    check(dictionary.size * 1024 === tiles.length, "Wrong type palette");
    const unusable = new Set();
    function glyph(s) {
      if (dictionary.has(s)) return { ...body(dictionary.get(s)), label: s };
      if (!unusable.size)
        for (const v of ["\u{10ffff}", "\u0378", "\ufffd", "\u{f0000}"])
          unusable.add(FormEngine.key(cellInk(localFace(v))));
      const g = localFace(s),
        u = cellInk(g);
      check(
        !unusable.has(FormEngine.key(u)) && u.some((x) => x),
        "No printable font for " + s + " · Please supply a picture",
      );
      return { ...g, label: s, external: true };
    }
    return {
      dictionary,
      print(s, limit = 320) {
        const glyphs = Array.from(s);
        check(
          glyphs.length >= 1 && glyphs.length <= limit && !/[\u0000-\u001f\u007f\ud800-\udfff]/u.test(s),
          "Use 1–" + limit + " printable cells",
        );
        return glyphs.map(glyph);
      },
    };
  }
  function photo(split, src, mode = "auto") {
    if (PocketFrame.tagged(src)) return { route: "frame", cells: PocketFrame.read(src) };
    if (mode === "single") return { route: "single", cells: [PocketCamera.resize(src)] };
    if (mode === "plain") return PocketCamera.segment(src);
    const r = src.width / src.height;
    // A near-square image with one apparent mark is also a complete field.
    // Projection sees the unlabelled ink. A disagreeing multi-line cut is
    // presented for inspection, never silently discarded.
    if (mode === "auto" && r >= 0.61 && r <= 1.56) {
      const simple = PocketCamera.segment(src);
      if (simple.cells.length === 1) return { route: "single", cells: [PocketCamera.resize(src)] };
    }
    return split ? PocketColumn.segment(src, mode) : PocketCamera.segment(src, mode);
  }
  async function restore(data) {
    const text = printable(data.font.chars, await unpack(data.font.tiles));
    const headers = Array.from(data.labels, (c) => text.dictionary.get(c));
    const codec = PocketInput.tokens(await unpack(data.token));
    const { rows, refs, art } = data.book;
    const frame = FormLink.make(headers);
    const addresses = [];
    const fields = rows.map((r, i) => {
      for (const name of [r.head, ...r.names])
        if (text.dictionary.has(name)) addresses.push([i, text.dictionary.get(name)]);
      return r.fields;
    });
    const match = FormEngine.photoIndex(addresses);
    // A separate, reversible bibliographic link for a full digital plate.
    // Never turn it into a printed heading or feed it back to the selector.
    const byRaster = new Map();
    fields.forEach((field, row) =>
      field.forEach((ref, stage) => {
        if (ref === null) return;
        const key = refs[ref].raster;
        byRaster.set(key, byRaster.has(key) ? null : { row, stage, ref });
      }),
    );
    async function identify(g) {
      if (
        g.width !== g.height ||
        g.rgba.length !== 4 * g.width * g.height ||
        !(data.archive ? [32, 64] : [128]).includes(g.width)
      )
        return null;
      const plane = new Uint8Array(g.width * g.height);
      for (let i = 0, j = 0; i < plane.length; i++, j += 4) {
        const x = g.rgba[j];
        if (x !== g.rgba[j + 1] || x !== g.rgba[j + 2] || g.rgba[j + 3] !== 255) return null;
        plane[i] = x;
      }
      const hit = byRaster.get(await sha(plane));
      if (!hit) return null;
      const original = await drawing(hit.ref);
      return PocketEngine.same(original, g) ? { ...hit } : null;
    }
    const net = data.net && (await FormEngine.restore(data.net));
    if (data.split) PocketColumn.load(unbase(data.split.kernel), unbase(data.split.state));
    let near = null;
    if (data.camera) {
      const z = data.camera,
        encoder = await StrokeCamera.restore(z.eye);
      const raw = await unpack(z.vectors);
      let f;
      if (z.quantized) {
        const codes = new Int8Array(raw.buffer);
        check(codes.length % 128 === 0, "Incomplete direction");
        f = new Float32Array(codes.length);
        for (let i = 0; i < codes.length; i += 128) {
          let m = 0;
          for (let j = i; j < i + 128; j++) m += codes[j] * codes[j];
          check(m > 0, "Expected a nonzero direction");
          const r = 1 / Math.sqrt(m);
          for (let j = i; j < i + 128; j++) f[j] = codes[j] * r;
        }
      } else f = new Float32Array(raw.buffer);
      const rank = StrokeCamera.gallery(z.counts, f, z.cutoff);
      near = (cell) => {
        const r = rank(encoder.measure(cell));
        const candidates = r.best.map((item) => ({
          row: z.address[item.index],
          kind: z.kind[item.index][item.picture],
          score: item.s,
        }));
        return { candidates, lead: r.margin, passes: r.accepted, evidence: z.criteria };
      };
    }
    const cache = new Map();
    async function drawing(k) {
      const h = refs[k].png;
      if (cache.has(h)) return cache.get(h);
      const bytes = unbase(art[h]);
      check((await sha(bytes)) === h, "Drawing digest mismatch");
      const g = await PocketCamera.from(new Blob([bytes], { type: "image/png" }));
      const size = data.archive ? refs[k].side : 128;
      check(
        g.width === size && g.height === size && (data.archive ? [32, 64] : [128]).includes(size),
        "Original drawing has changed",
      );
      const plane = new Uint8Array(size * size);
      for (let i = 0; i < plane.length; i++) {
        const x = g.rgba[i * 4];
        check(
          g.rgba[i * 4 + 1] === x && g.rgba[i * 4 + 2] === x && g.rgba[i * 4 + 3] === 255,
          "Expected a grey plate",
        );
        plane[i] = x;
      }
      check((await sha(plane)) === refs[k].raster, "Drawing pixels changed");
      if (cache.size >= 256) cache.delete(cache.keys().next().value);
      cache.set(h, g);
      return g;
    }
    async function deliver(question, wire) {
      const out = frame.decode(wire, question.length),
        original = question[out.position];
      const row = match(cellInk(original));
      const reply = [original],
        items = [];
      if (row !== null)
        for (const i of out.plan) {
          const k = fields[row][i];
          reply.push(body(headers[i]));
          let g = null;
          if (k !== null) {
            g = await drawing(k);
            reply.push(g);
          }
          items.push({ stage: i, ref: k, image: g });
        }
      return {
        ...out,
        row,
        wire,
        items,
        reply,
        exactPlate: row === null ? await identify(original) : null,
      };
    }
    async function answer(question, exhaust = false) {
      check(net, "Preview has no fitted reader");
      const begin = performance.now(),
        ink = question.map(cellInk);
      const p = net.query(ink, headers, match, fields, exhaust);
      const wire = frame.encode(p.position, p.plan);
      const stop = performance.now();
      const z = await deliver(question, wire);
      check(
        z.position === p.position && z.plan.join() === p.plan.join() && z.row === p.row,
        "Address disagreement",
      );
      const queryCell = question[z.position];
      const neighbors = z.row === null && near && ink[z.position].some((x) => x) ? near(queryCell) : null;
      const final = performance.now();
      return {
        ...z,
        early: p.early,
        location: Array.from(p.pointer),
        mass: p.mass,
        logits: p.logits,
        neighbors,
        elapsed: final - begin,
        selector: stop - begin,
      };
    }
    return Object.freeze({
      answer,
      deliver,
      draw: drawing,
      identify,
      convert: (s) => text.print(s),
      passage: (s) => text.print(s.replace(/\r\n|[\t\n\r\u2028\u2029]/g, " "), 8192),
      photograph: (x, m) => photo(!!data.split, x, m),
      codec,
      rows,
      refs,
      headers,
      raw: (k) => unbase(art[refs[k].png]),
      inspect: near,
      find: (g) => match(cellInk(g)),
      printable: text.dictionary.size,
    });
  }
  return Object.freeze({ restore, cellInk, unpack, body, photo });
})();
