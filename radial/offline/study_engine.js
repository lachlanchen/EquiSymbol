// Everything below the input boundary is a sequence of naked RGBA cells.
// Exact spellings are optional and computed only on request.
const pen = EquiSymbolWriter;
const { meta, hash, ensure } = StudyAssets;
if (pen.card.sha256 !== meta.checkpoint)
  throw Error("Unexpected writer identity");
const bare = ({ width, height, rgba }) => ({
  width,
  height,
  rgba: new Uint8Array(rgba),
});
const copy = (cells) => cells.map(bare);
const same = (a, b) =>
  a.length === b.length && a.every((g, i) => PocketEngine.same(g, b[i]));
const prepare = async (...parts) => copy(await pen.prepare(...parts));
const name = async (cells) => pen.read({ events: [{ cells }] });
const read = async (events) => pen.read({ events });
const pause = () => new Promise((resolve) => setTimeout(resolve, 0));
const from = (blob) => PocketCamera.from(blob);

let collection = null;
const indices = new Map();
async function atlas() {
  if (!collection)
    collection = (async () => {
      await ensure("atlas");
      const record = JSON.parse(document.getElementById("pack").textContent);
      if (
        record.preview ||
        record.book.rows.length !== 1628 ||
        record.book.refs.length !== 3476
      )
        throw Error("Incomplete atlas");
      const model = await StudyAtlas.restore(record);
      return { model, chars: record.font.chars, notice: record.notice };
    })().catch((err) => {
      collection = null;
      throw err;
    });
  return collection;
}
async function converter(policy) {
  if (!Object.hasOwn(meta.tables, policy))
    throw Error("Unknown print inventory");
  if (!indices.has(policy))
    indices.set(
      policy,
      (async () => {
        const { model, chars } = await atlas();
        const { alphabet, packed, fallback } = await pen.inventory(chars);
        const more = new Map(fallback);
        await pause();
        const index =
          policy === "complete"
            ? AtlasIndex.compile(alphabet, packed, chars, model.stock, (c) =>
                more.get(c),
              )
            : AtlasBridge.compile(alphabet, packed, chars, model.stock);
        if ((await hash(index.table())) !== meta.tables[policy])
          throw Error("Wrong picture correspondence");
        return index;
      })().catch((err) => {
        indices.delete(policy);
        throw err;
      }),
    );
  return indices.get(policy);
}
async function lookup(question, policy = "complete") {
  if (!Array.isArray(question) || !question.length || question.length > 320)
    throw Error("Atlas requests take one to 320 marks");
  const input = await prepare(question);
  const index = await converter(policy);
  const { model } = await atlas();
  const normal = input.map((g) => PocketCamera.resize(g));
  const { cells, routes } = index.read(normal);
  const answer = await model.answer(cells);
  const subject = answer.row === null ? null : model.rows[answer.row];
  const items = answer.items.map((t) => ({
    ...t,
    image: t.image ? bare(t.image) : null,
    record: t.ref === null ? null : { ...model.refs[t.ref] },
  }));
  return {
    input,
    view: cells,
    routes,
    subject: subject ? structuredClone(subject) : null,
    exact: answer.exactPlate
      ? {
          ...answer.exactPlate,
          head: model.rows[answer.exactPlate.row].head,
          record: { ...model.refs[answer.exactPlate.ref] },
        }
      : null,
    alternatives: (answer.neighbors?.candidates ?? []).map((c) => ({
      ...c,
      head: model.rows[c.row].head,
    })),
    policy,
    scaled: input.map(
      (g, i) => g.width !== normal[i].width || g.height !== normal[i].height,
    ),
    selection: { ...answer, items, reply: copy(answer.reply) },
  };
}

// Construct the source solely from a row number. In particular this function
// cannot inspect the question, order chosen by the reader, or expected answer.
async function page(row, rotate = false) {
  if (row === null) return { cells: [], plates: [], row: null, rotated: false };
  const { model } = await atlas();
  if (!Number.isInteger(row) || row < 0 || row >= model.rows.length)
    throw Error("Unknown atlas entry");
  const entry = model.rows[row];
  const stages = entry.fields.flatMap((ref, i) => (ref === null ? [] : [i]));
  const plates = [],
    cells = await prepare(entry.head);
  for (const [j, stage] of stages.entries()) {
    const [en, zh] = meta.captions[stage];
    cells.push(...(await prepare("\n" + en + " / " + zh + " ")));
    const imageStage = stages[(j + (rotate ? 1 : 0)) % stages.length];
    const ref = entry.fields[imageStage];
    const g = bare(await model.draw(ref));
    plates.push({
      position: cells.length,
      stage,
      imageStage,
      ref,
      record: { ...model.refs[ref] },
    });
    cells.push(g);
  }
  return { row, cells, plates, rotated: !!rotate && stages.length > 1 };
}

async function compose(input, mode = "question", hit = null) {
  if (!["question", "page", "rotated"].includes(mode))
    throw Error("Unknown input arrangement");
  const original = await prepare(input);
  let sheet = { cells: [], plates: [], row: null, rotated: false };
  if (mode !== "question") {
    if (!hit || !same(original, hit.input))
      throw Error("Read the changed question first");
    sheet = await page(hit.selection.row, mode === "rotated");
  }
  const prefix = sheet.cells.length
    ? [...sheet.cells, ...(await prepare("\n\n"))]
    : [];
  const question = [...prefix, ...original];
  if (question.length > 1020)
    throw Error("The writer takes at most 1,020 marks with the page included");
  return {
    mode,
    sheet,
    original,
    offset: prefix.length,
    question,
    source: null,
  };
}

function origins(bundle, events) {
  const found = [];
  for (const [i, item] of events.entries()) {
    if (item.action !== "lift") continue;
    const o = item.origin;
    if (!o || (o.section !== "question" && o.section !== "source"))
      throw Error("Missing image reference");
    const input = bundle[o.section];
    if (
      !input ||
      !Number.isInteger(o.first) ||
      !Number.isInteger(o.stop) ||
      o.first < 0 ||
      o.stop > input.length ||
      o.first >= o.stop ||
      !same(item.cells, input.slice(o.first, o.stop))
    )
      throw Error("The writer's returned pictures differ from the source");
    if (o.section === "question")
      for (const plate of bundle.sheet.plates) {
        if (plate.position >= o.first && plate.position < o.stop)
          found.push({ event: i, cell: plate.position - o.first, ...plate });
      }
  }
  return found;
}

async function write(bundle, options = {}) {
  const result = await pen.write(bundle.question, {
    ...options,
    source: bundle.source,
  });
  return { result, plates: origins(bundle, result.events) };
}

async function scan(input, view = "lines") {
  const original = input instanceof Blob ? await from(input) : input;
  const report = await pen.scan(original, view);
  // Preserve the original cuts even if the learned layer chose a standard cell.
  return { original, report, cells: copy(report.cells) };
}
async function libraryInfo() {
  const { model, notice } = await atlas();
  return {
    notice,
    credits: model.refs.map(({ page, file, license, creator, png }) => ({
      page,
      file,
      license,
      creator,
      png,
    })),
    rows: model.rows.length,
  };
}
return Object.freeze({
  pen,
  prepare,
  from,
  scan,
  read,
  name,
  lookup,
  page,
  compose,
  write,
  same,
  copy,
  save: pen.save,
  saveDraft: pen.saveDraft,
  openDraft: pen.openDraft,
  cancel: pen.cancel,
  libraryInfo,
  png: PocketFrame.png,
  font: converter,
  mark: async (file) => copy((await pen.cut(file, "mark")).cells)[0],
  digest: hash,
  meta,
});
