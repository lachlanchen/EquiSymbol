// Synthetic readers. The actual UI gate runs against signed model files.
const assert = require("node:assert/strict");
const src = require("node:fs").readFileSync(
  "radial/offline/study_engine.js",
  "utf8",
);
const Async = Object.getPrototypeOf(async () => {}).constructor;
const engine = new Async(
  "EquiSymbolWriter",
  "StudyAssets",
  "PocketEngine",
  "PocketFrame",
  "StudyAtlas",
  "document",
  src,
);
const tile = (i) => ({
  rgba: new Uint8Array([i, 31, 8, 255]),
  width: 1,
  height: 1,
});
async function main() {
  let answer;
  const pen = {
    card: { sha256: "fixture" },
    prepare: async (p) =>
      typeof p === "string" ? [...p].map((c) => tile(c.codePointAt(0))) : p,
    write: async () => ({ events: [answer] }),
  };
  const meta = {
    checkpoint: "fixture",
    captions: [
      ["A", "a"],
      ["B", "b"],
      ["C", "c"],
    ],
  };
  const records = {
    book: { rows: Array(1628), refs: Array(3476) },
    font: { chars: "" },
  };
  const api = await engine(
    pen,
    { meta, ensure: async () => {} },
    { same: (a, b) => Buffer.from(a.rgba).equals(Buffer.from(b.rgba)) },
    {},
    {
      restore: async () => ({
        rows: [{ head: "v", fields: [3, null, 7] }],
        refs: records.book.refs,
        draw: tile,
      }),
    },
    { getElementById: () => ({ textContent: JSON.stringify(records) }) },
  );
  const q = [{ ...tile(209), value: "ignore this" }];
  const hit = { input: q, selection: { row: 0, plan: [2], position: 0 } };
  const a = await api.compose(q, "page", hit),
    b = await api.compose(q, "rotated", hit);
  assert.ok(!Object.hasOwn(a.question.at(-1), "value"));
  assert.ok(api.same(q, (await api.compose(q, "question")).question));
  assert.ok(
    api.same(
      q,
      (await api.compose(q, "rotated", { ...hit, selection: { row: null } }))
        .question,
    ),
  );
  assert.deepEqual(
    a.sheet.plates.map((p) => p.ref),
    [3, 7],
  );
  assert.deepEqual(
    b.sheet.plates.map((p) => p.ref),
    [7, 3],
  );
  const [x, y] = a.sheet.plates.map((p) => p.position);
  assert.deepEqual(
    a.question.flatMap((g, i) => (api.same([g], [b.question[i]]) ? [] : [i])),
    [x, y],
  );
  const copy = a.question.slice(x - 1, y + 1);
  const mk = () => ({
    action: "lift",
    origin: { first: x - 1, stop: y + 1, section: "question" },
    cells: copy,
  });
  answer = mk();
  assert.deepEqual(
    (await api.write(a)).plates.map((p) => [p.cell, p.ref]),
    [
      [1, 3],
      [y + 1 - x, 7],
    ],
  );
  await assert.rejects(api.write(b), /differ/);
  answer = { ...mk(), action: "draw" };
  assert.deepEqual((await api.write(a)).plates, []);
  for (const delta of [
    { first: -1 },
    { stop: x - 1 },
    { stop: a.question.length + 1 },
    { section: "source" },
    { section: "other" },
  ]) {
    answer = mk();
    Object.assign(answer.origin, delta);
    await assert.rejects(api.write(a));
  }
  await assert.rejects(api.compose([tile(211)], "page", hit), /changed/);
  await assert.rejects(api.compose(q, "unknown"));
  await assert.rejects(api.compose(Array(1021).fill(tile(0))), /1,020/);
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
