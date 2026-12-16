// Pass only PNGs to the reader. Return all measured pixels before examining
// any typed control. All free generation begins from these cells alone.
async ({ raster, rgba, maximum = 192 }) => {
  const pen = window.EquiSymbolWriter;
  const b64 = (a) => {
    let s = "";
    for (let i = 0; i < a.length; i += 8192)
      s += String.fromCharCode(...a.subarray(i, i + 8192));
    return btoa(s);
  };
  const pack = (g) => [g.width, g.height, b64(g.rgba)];
  const bytes = Uint8Array.from(atob(raster), (c) => c.charCodeAt(0));
  const file = new Blob([bytes], { type: "image/png" });
  const page = await PocketCamera.from(file);
  const src = await crypto.subtle.digest("SHA-256", page.rgba);
  const digest = Array.from(new Uint8Array(src), (v) =>
    v.toString(16).padStart(2, "0"),
  ).join("");
  if (digest !== rgba[2] || page.width !== rgba[0] || page.height !== rgba[1])
    throw Error("Archive and displayed RGBA differ");
  const t0 = performance.now();
  let line;
  try {
    line = await pen.scan(file, "lines", true);
  } catch (err) {
    return {
      decoded: digest,
      readError: err.message,
      scanMs: performance.now() - t0,
    };
  }
  const scanMs = performance.now() - t0;
  if (line.route !== "learned") throw Error("Wrong path");
  const { bands, cells, hits, positions } = line;
  const t1 = performance.now();
  let reply;
  try {
    reply = await pen.write(cells, { maximum });
  } catch (err) {
    reply = { failure: err.message };
  }
  const writeMs = performance.now() - t1;
  const output = reply.failure
    ? reply
    : {
        stop: reply.stop,
        events: reply.events.map((e) => ({
          action: e.action,
          begin: e.begin ?? null,
          end: e.end ?? null,
          cells: e.cells.map(pack),
        })),
      };
  return {
    decoded: digest,
    scanMs,
    writeMs,
    output,
    positions,
    cells: cells.map(pack),
    hits: hits.map((p) => ({ ...p, original: pack(p.original) })),
    bands: bands.map((b) => ({ ...b, pixels: b64(b.pixels) })),
  };
};
