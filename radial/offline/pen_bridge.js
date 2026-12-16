// Public browser interface. A worker owns all weights, caching and inference.
const EquiSymbolWriter = (() => {
  "use strict";
  let next = 0,
    worker = null,
    ready = null;
  const live = new Map();
  const card = Object.freeze(
    JSON.parse(document.getElementById("pen-card").textContent),
  );
  function stop(reason = new DOMException("Writer stopped", "AbortError")) {
    if (worker) worker.terminate();
    worker = null;
    ready = null;
    for (const { reject } of live.values()) reject(reason);
    live.clear();
  }
  function request(op, args, onEvent) {
    const id = ++next;
    return new Promise((resolve, reject) => {
      live.set(id, { resolve, reject, onEvent });
      try {
        worker.postMessage({ op, id, args });
      } catch (err) {
        live.delete(id);
        reject(err);
      }
    });
  }
  function restore() {
    if (ready) return ready;
    const code = document.getElementById("pen-worker").textContent;
    const url = URL.createObjectURL(
      new Blob([code], { type: "text/javascript" }),
    );
    try {
      worker = new Worker(url, { name: "EquiSymbol visual writer" });
    } finally {
      URL.revokeObjectURL(url);
    }
    const instance = worker;
    worker.onerror = (e) => {
      if (worker === instance) stop(Error(e.message || "Worker failed"));
    };
    worker.onmessageerror = () => {
      if (worker === instance) stop(Error("Invalid worker reply"));
    };
    worker.onmessage = ({ data }) => {
      const task = live.get(data.id);
      if (!task) return;
      if (data.event) {
        try {
          task.onEvent(data.event);
        } catch (e) {
          live.delete(data.id);
          task.reject(e);
        }
        return;
      }
      live.delete(data.id);
      if (data.error) task.reject(Error(data.error));
      else task.resolve(data.value);
    };
    const payload = JSON.parse(document.getElementById("pen-data").textContent);
    ready = request("load", payload).catch((error) => {
      if (worker === instance) stop(error);
      throw error;
    });
    return ready;
  }
  async function call(op, args, progress) {
    const boot = restore();
    await boot;
    if (boot !== ready) throw new DOMException("Writer stopped", "AbortError");
    return request(op, args, progress);
  }
  function write(
    question,
    {
      source = null,
      maximum = 192,
      history = [],
      inspect = false,
      onEvent = null,
    } = {},
  ) {
    if (onEvent !== null && typeof onEvent !== "function")
      throw TypeError("Expected a callback");
    return call(
      "write",
      {
        question,
        options: { source, maximum, history, inspect, progress: !!onEvent },
      },
      onEvent,
    );
  }
  async function cut(blob, mode = "auto") {
    if (!["auto", "vertical", "horizontal", "mark"].includes(mode))
      throw Error("Unknown page layout");
    return PocketCamera.segment(await PocketCamera.from(blob), mode);
  }
  const prepare = (...parts) => call("prepare", parts);
  const read = (result) => call("read", result);
  const observe = (g) => call("observe", g);
  const clear = () => call("clear");
  // A draft keeps only what we can feed back. Rails are part of the
  // picture. They never enter the camera or the writer.
  const bars = [
    [49, 86, 170, 255],
    [204, 143, 25, 255],
    [190, 71, 35, 255],
    [10, 105, 80, 255],
    [107, 191, 156, 255],
    [131, 65, 166, 255],
    [60, 64, 63, 255],
  ];
  const sign = [...bars, bars[0]];
  const joint = [89, 118, 103, 255];
  function expect(ok, msg = "Invalid draft PNG") {
    if (!ok) throw new Error(msg);
  }
  function block(k) {
    const g = PocketFrame.rgba(3, 3);
    for (let i = 0; i < 36; i += 4) g.rgba.set(bars[k], i);
    return g;
  }
  function tile(g, stamp = false) {
    expect(
      g &&
        Number.isInteger(g.width) &&
        Number.isInteger(g.height) &&
        Math.min(g.width, g.height) >= 1 &&
        Math.max(g.width, g.height) <= 128 &&
        (g.rgba instanceof Uint8Array || g.rgba instanceof Uint8ClampedArray) &&
        g.rgba.length === 4 * g.width * g.height,
      "Each draft tile must fit 128 × 128 pixels",
    );
    if (stamp) {
      const a = g.rgba;
      expect(
        g.width === 16 && g.height === 16,
        "A drawing must be 16 × 16 pixels",
      );
      for (let i = 0; i < a.length; i += 4)
        expect(
          a[i] === a[i + 1] && a[i] === a[i + 2] && a[i + 3] === 255,
          "Keep drawings opaque gray",
        );
    }
    return g;
  }

  async function saveDraft(
    { question, source = null, history = [] },
    columns = 16,
  ) {
    const cells = [],
      keys = [];
    function add(g, k) {
      expect(cells.length < 960, "A draft holds up to 960 tiles");
      cells.push(tile(g, k === 2));
      keys.push(k);
    }
    expect(Array.isArray(question) && question.length > 0, "Missing question");
    for (const g of question) add(g, 0);
    if (source !== null) {
      expect(
        Array.isArray(source) && source.length > 0,
        "Use a nonempty source",
      );
      for (const g of source) add(g, 1);
    }
    expect(Array.isArray(history) && history.length <= 257);
    let n = 0;
    for (const [i, e] of history.entries()) {
      const group = e?.cells;
      expect(Array.isArray(group), "Missing event cells");
      if (e.action === "halt") {
        expect(
          !group.length && i === history.length - 1,
          "Unexpected end event",
        );
        break;
      }
      expect(++n <= 256, "Too many steps");
      if (e.action === "find" || e.action === "break") {
        expect(group.length === 0);
        const k = e.action === "find" ? 5 : 6;
        add(block(k), k);
      } else if (e.action === "draw") {
        expect(group.length === 1);
        add(group[0], 2);
      } else {
        expect(
          (e.action === "ink" || e.action === "lift") && group.length,
          "Unknown event",
        );
        for (const [j, g] of group.entries()) add(g, j ? 4 : 3);
      }
    }
    const out = PocketFrame.sheet(cells, columns),
      w = out.width,
      p = out.rgba;
    const nx = Math.min(cells.length, columns),
      dx = (w - 5) / nx;
    const dy = (out.height - 5) / Math.ceil(cells.length / nx);
    for (const [i, c] of sign.entries()) p.set(c, 4 * (2 * w + i));
    for (const [i, k] of keys.entries()) {
      const x = 4 + (i % nx) * dx,
        y = 4 + Math.floor(i / nx) * dy;
      for (let u = x + 1; u < x + dx - 1; u++)
        p.set(bars[k], 4 * ((y + 1) * w + u));
    }
    return PocketFrame.png(out);
  }

  async function openDraft(blob) {
    expect(
      blob instanceof Blob && blob.size <= 24 * 1024 * 1024,
      "Use a PNG up to 24 MiB",
    );
    const data = new Uint8Array(await blob.arrayBuffer()),
      buffer = new DataView(data.buffer);
    expect(
      data.length >= 57 &&
        data[24] === 8 &&
        data[25] === 6 &&
        !data[26] &&
        !data[27] &&
        !data[28],
      "Use a single 8-bit RGBA draft PNG",
    );
    // PocketFrame.pixels checks the signature, lengths, CRCs and image data.
    let count = 0,
      done = false;
    for (let at = 8; at + 12 <= data.length; ) {
      const n = buffer.getUint32(at),
        key = String.fromCharCode(...data.subarray(at + 4, at + 8));
      at += n + 12;
      expect(at <= data.length && ++count <= 4096);
      if (key === "IEND") {
        done = n === 0 && count >= 3 && at === data.length;
        break;
      }
      expect(
        count === 1 ? key === "IHDR" && n === 13 : key === "IDAT",
        "Use an original draft without metadata",
      );
    }
    expect(done);
    const src = await PocketFrame.pixels(blob);
    expect(
      src && src.width >= 10 && src.height >= 10 && PocketFrame.tagged(src),
    );
    const { width: w, height: h, rgba: p } = src;
    const match = (x, y, c) => c.every((v, i) => p[4 * (y * w + x) + i] === v);
    expect(
      sign.every((c, i) => match(i, 2, c)),
      "Missing draft rails",
    );
    p.fill(255, 8 * w, 8 * w + 4 * sign.length);
    function step(n, horizontal) {
      let i = 5;
      for (
        ;
        i < n && !(horizontal ? match(i, 0, joint) : match(0, i, joint));
        i++
      );
      const d = i - 4;
      expect(
        i < n && d >= 5 && d <= 132 && (n - 5) % d === 0,
        "Invalid draft ruler",
      );
      return d;
    }
    const dx = step(w, true),
      dy = step(h, false),
      nx = (w - 5) / dx,
      ny = (h - 5) / dy;
    expect(nx <= 256 && nx * (ny - 1) < 960);
    const keys = [];
    for (let i = 0; i < nx * ny; i++) {
      const x = 4 + (i % nx) * dx,
        y = 4 + Math.floor(i / nx) * dy;
      if (!match(x, y, joint)) break;
      const k = bars.findIndex((c) => match(x + 1, y + 1, c));
      expect(k >= 0 && i < 960, "Invalid draft bar");
      for (let u = x + 1; u < x + dx - 1; u++)
        expect(match(u, y + 1, bars[k]), "Broken draft bar");
      p.fill(255, 4 * ((y + 1) * w + x + 1), 4 * ((y + 1) * w + x + dx - 1));
      keys.push(k);
    }
    const cells = PocketFrame.read(src),
      question = [],
      source = [],
      history = [];
    expect(keys.length === cells.length);
    for (const [i, k] of keys.entries()) {
      const g = tile(cells[i], k === 2);
      if (k === 0 && !history.length && !source.length) question.push(g);
      else if (k === 1 && !history.length) source.push(g);
      else if (k === 2 || k === 3)
        history.push({ action: k === 2 ? "draw" : "ink", cells: [g] });
      else if (k === 4 && history.at(-1)?.action === "ink")
        history.at(-1).cells.push(g);
      else if ((k === 5 || k === 6) && PocketEngine.same(g, block(k)))
        history.push({ action: k === 5 ? "find" : "break", cells: [] });
      else throw Error("Unexpected field, strip continuation or control ink");
    }
    expect(
      question.length && history.length <= 256,
      "Missing question or too many steps",
    );
    return { question, source: source.length ? source : null, history };
  }

  const save = (cells) => PocketFrame.png(PocketFrame.sheet(cells));
  return Object.freeze({
    card,
    restore,
    prepare,
    observe,
    write,
    read,
    save,
    saveDraft,
    openDraft,
    cut,
    clear,
    cancel: () => stop(),
  });
})();
window.EquiSymbolWriter = EquiSymbolWriter;
