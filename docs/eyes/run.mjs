import { requireThat, grey, lines, printText } from "./retina.mjs";
import { decompress, sha, loadEngine, openBook, answer } from "./reader.mjs";
import { loadCarrier } from "./carrier.mjs";

function renderOther(c) {
  const canvas = new OffscreenCanvas(28, 44);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.fillStyle = "white";
  context.fillRect(0, 0, 28, 44);
  context.fillStyle = "black";
  context.font = '28px "Noto Sans CJK SC", sans-serif';
  context.fillText(c, 0, 32, 28);
  return {
    w: 28,
    h: 44,
    pixels: grey(context.getImageData(0, 0, 28, 44).data),
  };
}

async function readPhoto(blob) {
  requireThat(
    blob.size > 0 && blob.size <= 16 * 1024 * 1024,
    "Use an image under 16 MiB",
  );
  const head = new Uint8Array(await blob.slice(0, 12).arrayBuffer());
  requireThat(
    (head[0] === 137 && head[1] === 80 && head[2] === 78 && head[3] === 71) ||
      (head[0] === 255 && head[1] === 216 && head[2] === 255) ||
      String.fromCharCode(...head.slice(8, 12)) === "WEBP",
    "Use a PNG, JPEG or WebP image",
  );
  const raw = await createImageBitmap(blob);
  try {
    requireThat(
      raw.width * raw.height <= 32000000 &&
        Math.max(raw.width, raw.height) <= 16384,
      "Choose a smaller image",
    );
    const scale = Math.min(1, 3000 / Math.max(raw.width, raw.height));
    const w = Math.max(1, Math.round(raw.width * scale)),
      h = Math.max(1, Math.round(raw.height * scale));
    const canvas = new OffscreenCanvas(w, h);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, w, h);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(raw, 0, 0, w, h);
    return { w, h, pixels: grey(ctx.getImageData(0, 0, w, h).data) };
  } finally {
    raw.close();
  }
}

function cellView(c) {
  const pixels = grey(c.rgba);
  if (c.h >= 24 && c.h <= 68 && c.w <= 928) {
    const gap = pixels.every((x) => x === 255);
    return gap
      ? {
          w: Math.min(c.w, 18),
          h: c.h,
          gap,
          pixels: new Uint8Array(Math.min(c.w, 18) * c.h).fill(255),
        }
      : { w: c.w, h: c.h, pixels };
  }
  const w = Math.min(864, Math.max(1, Math.round((44 * c.w) / c.h)));
  const canvas = new OffscreenCanvas(c.w, c.h);
  const ctx = canvas.getContext("2d");
  ctx.putImageData(
    new ImageData(new Uint8ClampedArray(c.rgba), c.w, c.h),
    0,
    0,
  );
  const dst = new OffscreenCanvas(w, 44).getContext("2d");
  dst.fillStyle = "white";
  dst.fillRect(0, 0, w, 44);
  dst.drawImage(canvas, 0, 0, w, 44);
  return { w, h: 44, pixels: grey(dst.getImageData(0, 0, w, 44).data) };
}

async function assemble(letter, query, codec) {
  if (query.kind === "photo")
    return { image: await readPhoto(query.file), fallback: 0 };
  if (query.kind === "marks") {
    requireThat(query.file.size <= 24 << 20, "Choose a smaller EQG stream");
    const packet = await codec.open(
      new Uint8Array(await query.file.arrayBuffer()),
    );
    requireThat(
      packet.cells.length > 0 && packet.cells.length <= 512,
      "Choose a short stream of marks",
    );
    return { image: lines(packet.cells.map(cellView)), fallback: 0 };
  }
  return printText(letter, query.text, renderOther);
}

async function load() {
  const json = await fetch("./release.json", { cache: "no-cache" });
  if (!json.ok) throw new Error("Unable to open the reader release");
  const meta = await json.json();
  requireThat(meta.format === "atlas/1");
  let size = 0;
  async function asset(name, compressed = true) {
    requireThat(/^[0-9a-f]{64}$/.test(meta.hashes[name]));
    const response = await fetch(
      "./" + name + "?v=" + meta.hashes[name].slice(0, 16),
    );
    requireThat(response.ok, "Unable to open " + name);
    const bytes = new Uint8Array(await response.arrayBuffer());
    requireThat(
      (await sha(bytes)) === meta.hashes[name],
      "Changed model data. Reload the page.",
    );
    size += bytes.length;
    return compressed ? decompress(bytes) : bytes;
  }
  const begin = performance.now();
  const engine = Promise.all([
    asset("eye.wasm", false),
    asset("eye.bin", false),
    asset("alphabet.bin"),
  ]).then((a) => loadEngine(...a));
  const book = asset("plates.bin").then(openBook);
  const codec = asset("packet.bin").then((v) =>
    loadCarrier(JSON.parse(new TextDecoder().decode(v))),
  );
  const [eye, atlas, carrier] = await Promise.all([engine, book, codec]);
  postMessage({
    ready: true,
    elapsed: performance.now() - begin,
    bytes: size,
    fit: meta.fit,
    entries: atlas.entries.size,
    parameters: eye.parameters,
    templates: eye.templates,
  });
  return { eye, atlas, carrier };
}
let active = false;
async function run({ eye, atlas, carrier }, q) {
  const { image, fallback } = await assemble(eye.font, q, carrier);
  const {
    decision: d,
    marks,
    status,
    packet,
    ms,
  } = await answer(eye, atlas, carrier, image);
  const { order, points, where, lower, title, layout } = d;
  const { input, regions, shear } = layout;
  // Transport only the selected drawings, never the shared backing buffer.
  const result = {
    id: q.id,
    packet,
    ms,
    status,
    title,
    points,
    order,
    lower,
    captions: order.captions.map((c) => atlas.labels.get(c).text),
    cells: marks.map((m) => m.digest),
    focus: where
      ? { x: where.x, y: where.y - 32 - (where.x - (image.w >> 1)) * shear }
      : null,
    regions,
    shear,
    fallback,
  };
  if (q.brief) {
    postMessage({
      ...result,
      source: await sha(image.pixels),
      strip: await sha(input),
    });
  } else {
    const views = marks.map((m) => ({
      ...m,
      image: { ...m.image, pixels: m.image.pixels.slice() },
    }));
    postMessage({ ...result, image, marks: views, input });
  }
}

const start = load().catch((e) => {
  postMessage({ failed: String(e.message || e) });
  return null;
});
self.onmessage = async ({ data }) => {
  if (active) {
    postMessage({ id: data.id, error: "Still reading" });
    return;
  }
  active = true;
  try {
    const dataModel = await start;
    if (dataModel) await run(dataModel, data);
  } catch (e) {
    postMessage({ id: data.id, error: String(e.message || e) });
  } finally {
    active = false;
  }
};
