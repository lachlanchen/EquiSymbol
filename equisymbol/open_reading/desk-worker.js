// Appended after the same inference engine used by the offline evaluation.
// This worker has no I/O. Reuse the observed page when only the question changes.
{
  let book, cached;
  async function run({ op, payload, expected, page, question, version }) {
    if (op === "load") {
      ({ book } = await openReader(payload, expected));
      self.postMessage({ op: "ready" });
      return;
    }
    if (op === "forget") {
      cached = null;
      return;
    }
    if (!book) throw Error("Open the model first.");
    const t = performance.now();
    const scan = (d, label) =>
      book.surface(d, 4096, (i, n) =>
        self.postMessage({ op: "scan", label, i, n }),
      );
    let p = cached?.version === version ? cached.field : null;
    const reused = !!p;
    if (!p) {
      cached = null;
      p = await scan(page, "p");
      cached = { version, field: p };
    }
    const q = question ? await scan(question, "q") : null;
    const camera = performance.now();
    const { answer, first, end, logMass, runs } = q
      ? book.locate(p, q)
      : { answer: p, first: 0, end: p.keys.length };
    const located = performance.now();
    const issue = await book.issue(answer);
    const { observed, proposed, eqr } = issue;
    self.postMessage(
      {
        op: "reply",
        p: book.summary(p),
        q: q ? book.summary(q) : null,
        first,
        end,
        logMass,
        runs,
        reused,
        observed,
        proposed,
        eqr,
        cuts: answer.cuts,
        original: answer.original,
        reading: answer.reading,
        text: issue.text,
        count: issue.count,
        unknown: issue.unknown,
        anonymous: issue.anonymous,
        ms: {
          read: camera - t,
          find: located - camera,
          pack: performance.now() - located,
        },
      },
      [...new Set([observed.data.buffer, proposed.data.buffer, eqr.buffer])],
    );
  }
  self.onmessage = ({ data }) =>
    run(data).catch((e) =>
      self.postMessage({ op: "failed", error: e.message || String(e) }),
    );
}
