function localReader(kernel, spec) {
  const vision = paperScanner(kernel, spec),
    ink = glyphExchange(spec);
  const crop = (image, [l, t, r, b]) => {
    const w = r - l,
      h = b - t,
      data = new Uint8Array(w * h * 4);
    for (let i = 0; i < h; i++) {
      let start = ((t + i) * image.width + l) * 4;
      data.set(image.data.subarray(start, start + 4 * w), i * w * 4);
    }
    return { w, h, data };
  };
  // Original-ink EQG packets can contain only crops and no alphabet marks.
  // Reassemble one run before asking the line model to interpret its pixels.
  // Keep the byte stream itself immutable. No prior transcript crosses this step.
  function joinCuts(cells) {
    const groups = [];
    let row = [],
      w = 0,
      h = 0,
      width = 0,
      height = 0,
      prev = 0;
    function finish() {
      if (!row.length) return;
      groups.push({ row, h, w });
      width = Math.max(width, w);
      height += h + 6;
      row = [];
      w = h = prev = 0;
    }
    for (const g of cells) {
      if (
        g.w === 1 &&
        g.h === 1 &&
        g.data[0] > 200 &&
        g.data[1] > 200 &&
        g.data[2] > 200
      ) {
        finish();
        continue;
      }
      if (prev && g.h !== prev) finish();
      prev = g.h;
      row.push(g);
      w += g.w;
      h = g.h;
    }
    finish();
    if (
      !groups.length ||
      width < 2 ||
      height * width > 16e6 ||
      groups.length > 120 ||
      Math.max(height, width) > 16000
    )
      throw Error("Use a shorter stream of source cuts.");
    const data = new Uint8ClampedArray(width * height * 4);
    data.fill(255);
    let y = 3;
    for (const group of groups) {
      let x = 0;
      for (const g of group.row) {
        for (let k = 0; k < g.h; k++)
          data.set(
            g.data.subarray(k * g.w * 4, (k + 1) * g.w * 4),
            ((y + k) * width + x) * 4,
          );
        x += g.w;
      }
      y += group.h + 6;
    }
    return { data, width, height };
  }
  async function field(input, limit, report) {
    if (input.kind === "image") return vision.read(input.image, limit, report);
    if (input.kind === "text")
      return { keys: kernel.entered(input.text, limit) };
    if (input.kind === "eqg") {
      const packet = await ink.unpack(input.buffer, limit);
      if (!packet.keys.every((i) => i === 95)) return packet;
      const stitched = joinCuts(packet.cells);
      const r = vision.read(stitched, limit, report);
      r.stitched = stitched;
      return r;
    }
    throw Error("Choose a text, glyph or image input");
  }
  function original(input, page, i) {
    if (page.cuts) return crop(page.stitched ?? input.image, page.cuts[i]);
    if (page.cells) return page.cells[i];
    return ink.alphabet[page.keys[i]];
  }
  function record(page) {
    return {
      text: kernel.text(page.keys),
      count: page.keys.length,
      unknown: page.keys.filter((x) => x === 95).length,
      lines: page.lines ?? 0,
      rescanned: !!page.stitched,
    };
  }
  async function read(a, b, report) {
    const p = await field(a, 4096, (i, n) => report("passage", i, n));
    const q = await field(b, 256, (i, n) => report("question", i, n));
    for (const z of [p, q])
      if (z.keys.every((i) => i === 95 || !i))
        throw Error("No known print in this input. Try the full reader.");
    report("attention");
    const { answer, left, right, bank, views, posterior } = kernel.question(
      p.keys,
      q.keys,
    );
    let marks = [],
      cells = [],
      cuts = [];
    for (let j = 0; j < answer.length; j++) {
      let id = answer[j],
        v = ink.alphabet[id];
      const source = bank !== null ? v : original(a, p, left + j);
      cells.push(v ?? source);
      marks.push(source);
      if (p.cuts && bank === null) cuts.push(p.cuts[left + j]);
    }
    // The output really is a stream of native cells. Reuse the selected
    // source raster for an unknown letter. Only now project into strings.
    const view = await ink.pack(cells);
    const evidence = cuts.length ? await ink.pack(marks) : null;
    return {
      text: kernel.text(answer),
      cells,
      cuts,
      stitched: p.stitched,
      left,
      right,
      bank,
      views,
      posterior,
      passage: record(p),
      question: record(q),
      codes: view.ids,
      objects: view.objects,
      visible: view.data,
      source: evidence?.data ?? null,
    };
  }
  return read;
}

function workerSession() {
  let read = null;
  self.onmessage = async (e) => {
    const msg = e.data;
    try {
      if (msg.op === "init") {
        const binary = new Uint8Array(msg.weights);
        const h = new Uint8Array(await crypto.subtle.digest("SHA-256", binary));
        const sig = Array.from(h, (x) => x.toString(16).padStart(2, "0")).join(
          "",
        );
        if (sig !== msg.spec.digest)
          throw Error(
            "The local model file is incomplete. Open the original file again.",
          );
        const core = readerKernels(msg.wasm, msg.spec, binary);
        read = localReader(core, msg.spec);
        self.postMessage({ ready: true, digest: sig });
        return;
      }
      const now = performance.now();
      const out = await read(msg.a, msg.b, (k, i, n) =>
        self.postMessage({ progress: k, i, n }),
      );
      out.ms = performance.now() - now;
      self.postMessage({ out });
    } catch (err) {
      self.postMessage({ error: String(err?.message ?? err) });
    }
  };
}
