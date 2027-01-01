// Running locally in a dedicated worker with no network or file access.
{
  let common, writer;
  const show = (kind, more = {}) => postMessage({ kind, ...more });
  async function emit(key, piece, issue) {
    const x = issue || (await common.book.issue(piece));
    const { observed, proposed, eqr, text, count, unknown, anonymous } = x;
    show(key, {
      row: {
        observed,
        proposed,
        eqr,
        text,
        count,
        unknown,
        anonymous,
        original: piece.original,
        reading: piece.reading,
        angle: piece.tilt?.d ?? null,
        lines: piece.lines ?? null,
      },
    });
  }
  async function processInk({
    cmd,
    page,
    ask,
    correction,
    proof,
    reader,
    weights,
  }) {
    const t = performance.now();
    if (cmd === "load") {
      common = await openReader(reader, localReader());
      show("camera");
      writer = await installWriter(weights, common);
      show("ready", { ms: performance.now() - t });
      return;
    }
    if (!writer) throw Error("Open the model first.");
    const { book, wire } = common;
    const intake = (x, which) =>
      book.surface(x, 4096, (i, n) => show("scan", { which, i, n }));
    let p = await intake(page, "page");
    if (cmd === "edit") {
      const { slot, proposed } = correction;
      if (
        !Number.isInteger(slot) ||
        slot < 0 ||
        slot >= p.keys.length ||
        Array.from(proposed).length !== 1 ||
        /[\p{C}\p{Zl}\p{Zp}]/u.test(proposed)
      )
        throw Error("Choose one visible mark, or a single space.");
      const cell = wire.cell(proposed);
      if (wire.name(cell) !== proposed)
        throw Error("No exact reading for the replacement.");
      const next = p.reading.slice();
      next[slot] = cell;
      p = book.make(p.original, next);
    }
    const eye = performance.now();
    await emit("source", p);
    let q,
      reply,
      info = { cmd, camera_ms: eye - t };
    if (cmd === "translate") {
      const prog = (n, tile) => show("ink", { n, tile });
      const result = await writer.write(p, { progress: prog });
      const { encoder, decoder, parts, unknown, complete } = result;
      info = { ...info, complete, encoder, decoder, parts, unknown };
      if (!result.response)
        throw Error(
          "The model stopped without writing a translation. Try a shorter line.",
        );
      reply = await book.surface({
        kind: "eqr",
        buffer: result.response.eqr.buffer,
      });
      await emit("answer", reply, result.response);
    } else if (cmd === "answer") {
      q = await intake(ask, "question");
      await emit("question", q);
      const { first, end, answer, support } = book.locate(p, q);
      info = {
        ...info,
        first,
        end,
        accepted:
          proof && localFloor() !== null ? support >= localFloor() : null,
      };
      await emit("answer", answer);
    } else if (cmd !== "read" && cmd !== "edit")
      throw Error("Choose a reading action.");
    show("done", { info: { ...info, elapsed_ms: performance.now() - t } });
  }
  let chain = Promise.resolve();
  self.onmessage = ({ data }) => {
    chain = chain
      .then(() => processInk(data))
      .catch((e) => show("failed", { error: e.message || String(e) }));
  };
}
