// The passage selector sees only ink. Its decoded positions point back
// into the caller's original raster order, across window boundaries.
const PassageRelay = (() => {
  "use strict";
  function strip(cell) {
    return { width: cell.width, height: cell.height, rgba: cell.rgba };
  }
  async function digest(cells) {
    const { bank, ids } = PocketEngine.unique(cells);
    return PocketSheet.fingerprint(bank, ids);
  }
  function required(ok) {
    if (!ok) throw Error("The visual addresses do not match their source");
  }
  async function restore(bundle, atlas) {
    const engine = await PocketEngine.restore(bundle);
    async function read(question, page) {
      const then = performance.now();
      const q = question.map(strip),
        p = page.map(strip);
      const { decision, answer } = PocketScroll.select(engine, q, p);
      const located = performance.now();
      const focus = await atlas.answer(answer);
      const offset = decision.start + focus.position;
      required(
        answer.length === decision.length &&
          focus.position >= 0 &&
          focus.position < answer.length &&
          answer.every((g, i) => PocketEngine.same(g, p[decision.start + i])) &&
          PocketEngine.same(focus.reply[0], p[offset]),
      );
      return {
        question: q,
        page: p,
        decision,
        answer,
        focus,
        offset,
        locate_ms: located - then,
        total_ms: performance.now() - then,
      };
    }
    // The receiver uses just the two packets and the original anonymous page.
    // A caller can verify the page fingerprint before accepting a new address.
    async function replay(page, interval, mark) {
      const p = page.map(strip);
      const decision = PocketScroll.decode(interval);
      const answer = PocketScroll.cells(interval, p);
      const focus = await atlas.deliver(answer, mark);
      const offset = decision.start + focus.position;
      required(PocketEngine.same(focus.reply[0], p[offset]));
      return { page: p, decision, answer, focus, offset };
    }
    return Object.freeze({ read, replay, parameters: engine.parameters });
  }
  const hex = (bytes) => Array.from(bytes, (x) => x.toString(16).padStart(2, "0")).join("");
  async function record(result) {
    const { question: q, page: p, answer: a, decision: d, focus: f } = result;
    const stamps = await Promise.all([q, p, a, f.reply].map(digest));
    return {
      schema: "equiform-passage/1",
      question: { size: q.length, ink: stamps[0] },
      page: { size: p.length, ink: stamps[1] },
      address: { start: d.start, length: d.length, hex: hex(d.packet), ink: stamps[2] },
      selector: {
        mass: d.probability,
        alternative: d.alternative,
        views: d.views,
        intervals: d.intervals,
      },
      atlas: {
        position: f.position,
        page_index: result.offset,
        plan: f.plan,
        hex: hex(f.wire),
        ink: stamps[3],
      },
      measured: { passage_ms: result.locate_ms, both_ms: result.total_ms },
    };
  }
  return Object.freeze({ restore, digest, record, strip });
})();
