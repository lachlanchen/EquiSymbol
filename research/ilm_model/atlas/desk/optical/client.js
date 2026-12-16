async (source) => {
  const hex = async (raw) => {
    const h = await crypto.subtle.digest("SHA-256", raw);
    return Array.from(new Uint8Array(h), (v) =>
      v.toString(16).padStart(2, "0"),
    ).join("");
  };
  const digest = (g) => {
    const packed = new Uint8Array(g.rgba.length + 8);
    const info = new DataView(packed.buffer);
    info.setUint32(0, g.width, true);
    info.setUint32(4, g.height, true);
    packed.set(g.rgba, 8);
    return hex(packed);
  };
  const t = performance.now();
  const reader = await EquiSymbolStudy.open();
  const image = new Blob(
    [Uint8Array.from(atob(source), (c) => c.charCodeAt(0))],
    { type: "image/png" },
  );
  let z;
  try {
    z = await reader.scan(image, "review");
  } catch (e) {
    if (
      e.message === "No horizontal ink" ||
      e.message === "Expected 1 to 1,024 measured cells"
    )
      return { absent: e.message };
    throw e;
  }
  const dt = performance.now() - t;
  const report = z.report;
  if (
    report.route !== "learned" ||
    report.view !== "flat" ||
    report.review?.mode !== "certified"
  )
    throw Error("Wrong review route");
  const hits = await Promise.all(
    report.hits.map(async (h, i) => ({
      position: h.position,
      original: await digest(h.original),
      box: h.box,
      firstPicture: h.firstPicture ? await digest(h.firstPicture) : null,
      initial: h.initial,
      slot: h.slot,
      review: h.review,
      checked: h.reply?.checked ?? null,
      certified: h.reply?.certified ?? null,
      approximate: h.reply?.approximate ?? null,
      stream: await digest(z.cells[i]),
    })),
  );
  // Re-enter the returned physical stream independently of the scan operation.
  const ready = await reader.prepare(z.cells);
  if (!reader.same(z.cells, ready)) throw Error("Stream changed on re-entry");
  return {
    rgba: await hex(z.original.rgba),
    hits,
    requested: report.review.requested,
    total: report.review.total,
    ms: dt,
  };
};
