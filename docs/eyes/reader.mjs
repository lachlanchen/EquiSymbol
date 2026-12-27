// A request enters this layer as one photograph. No text is supplied to the net.
import { even, unroll, project, requireThat, rgba } from "./retina.mjs";

const U = Uint8Array;
const decoder = new TextDecoder("utf-8", { fatal: true });
export function bundle(bytes) {
  const n = new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true);
  requireThat(n % 4 === 0 && n + 4 <= bytes.byteLength);
  const info = JSON.parse(decoder.decode(bytes.subarray(4, 4 + n)));
  const block = ([at, count], T = U) => {
    requireThat(
      at >= 0 &&
        count >= 0 &&
        at + count <= bytes.byteLength - 4 - n &&
        count % T.BYTES_PER_ELEMENT === 0,
    );
    return new T(
      bytes.buffer,
      bytes.byteOffset + 4 + n + at,
      count / T.BYTES_PER_ELEMENT,
    );
  };
  return { info, block };
}
export async function sha(data) {
  return Array.from(new U(await crypto.subtle.digest("SHA-256", data)), (x) =>
    x.toString(16).padStart(2, "0"),
  ).join("");
}
export async function decompress(raw) {
  const stream = new Blob([raw])
    .stream()
    .pipeThrough(new DecompressionStream("deflate"));
  return new U(await new Response(stream).arrayBuffer());
}

function normalize(a, out, at) {
  let sum = 0,
    ss = 0;
  for (let j = 0; j < 120; j++) sum += a[j];
  const mean = sum / 120;
  for (let j = 0; j < 120; j++) ss += (a[j] - mean) ** 2;
  const scale = 1 / Math.max(1, Math.sqrt(ss));
  for (let j = 0; j < 120; j++) out[at + j] = (a[j] - mean) * scale;
}
function samples(view, dest) {
  // Area average 28 x 36 to 10 x 12, in units of a fifth pixel horizontally.
  let at = 0;
  const a = new U(120);
  for (let t = 3; t <= 11; t += 2)
    for (let l = 3; l <= 11; l += 2) {
      for (let y = 0; y < 12; y++)
        for (let x = 0; x < 10; x++) {
          let z = 0;
          for (let i = 0; i < 3; i++)
            for (
              let j = Math.floor((14 * x) / 5);
              j < Math.ceil((14 * x + 14) / 5);
              j++
            ) {
              const width =
                Math.min(14 * x + 14, 5 * j + 5) - Math.max(14 * x, 5 * j);
              z += width * view[(t + 3 * y + i) * 42 + l + j];
            }
          a[y * 10 + x] = even(z / 42);
        }
      normalize(a, dest, at);
      at += 120;
    }
}

const F = Float32Array;
export async function loadEngine(wasm, weights, letters) {
  const { instance } = await WebAssembly.instantiate(wasm, {
    env: { exp: Math.exp, sqrt: Math.sqrt },
  });
  const w = instance.exports;
  let start = Number(w.__heap_base.value);
  const { info, block } = bundle(weights);
  const { info: atlas, block: get } = bundle(letters);
  const index = atlas.alphabet,
    names = index.names;
  const font = { ...atlas.printer, pixels: get(atlas.printer.pixels) };
  const aliases = new Set(index.aliases);
  const serif = get(index.serif);
  const keys = get(index.small);
  const n = names.length;
  requireThat(
    n > 5 && n < 4200 && keys.length === n * 120 && atlas.captions.length === 6,
  );
  w.memory.grow(210);
  function reserve(T, length) {
    const b = new T(w.memory.buffer, start, length);
    start += (b.byteLength + 15) & ~15;
    return b;
  }
  const compiled = info.layers.map((l) => {
    const weight = reserve(F, l.weight[1] / 4),
      bias = reserve(F, l.bias[1] / 4);
    weight.set(block(l.weight, F));
    bias.set(block(l.bias, F));
    return { ...l, weight: weight.byteOffset, bias: bias.byteOffset };
  });
  const head = block(info.head, F);
  const planes = Array.from({ length: 3 }, () => reserve(F, 20 * 16 * 1024));
  const library = reserve(U, n * 28 * 36),
    thumb = reserve(F, n * 120);
  library.set(get(index.shapes));
  for (let i = 0; i < n; i++)
    normalize(keys.subarray(i * 120, (i + 1) * 120), thumb, 120 * i);
  const view = reserve(U, 42 * 50),
    query = reserve(F, 25 * 120);
  const items = reserve(Int32Array, 125),
    values = reserve(Float64Array, 250);

  function forward(pixels) {
    requireThat(pixels.length === 32 * 2048);
    const input = planes[0];
    for (let j = 0; j < pixels.length; j++) input[j] = pixels[j] / 255;
    let h = 32,
      cols = 2048;
    for (const [i, m] of compiled.entries()) {
      const a = planes[i % 3],
        b = planes[(i + 1) % 3];
      // For the last convolution of a residual unit read the plane from two steps back.
      const old = m.skip ? planes[(i + 2) % 3].byteOffset : 0;
      const [nc, channels, kh, kw, sy, sx, py, px, d] = m.shape;
      requireThat(h * cols * nc <= a.length);
      const oh = 1 + Math.floor((h + 2 * py - kh) / sy),
        ow = 1 + Math.floor((cols + 2 * px - 1 - (kw - 1) * d) / sx);
      requireThat(oh * ow * channels <= b.length);
      w.convolution(
        a.byteOffset,
        b.byteOffset,
        m.weight,
        m.bias,
        old,
        h,
        cols,
        ...m.shape,
      );
      h = oh;
      cols = ow;
    }
    requireThat(h === 1 && cols === 256);
    const hidden = planes[compiled.length % 3],
      output = new F(256 * 10);
    for (let t = 0; t < 256; t++)
      for (let j = 0; j < 10; j++) {
        let sum = head[97 * j + 96];
        for (let k = 0; k < 96; k++)
          sum += head[97 * j + k] * hidden[t * 96 + k];
        output[10 * t + j] = sum;
      }
    return output;
  }
  function focus(frame, x, y) {
    const u = even(x),
      v = even(y);
    let maximum = 0;
    for (let r = 0; r < 50; r++)
      for (let c = 0; c < 42; c++) {
        const i = u + c - 21,
          j = v + r - 25;
        const pixel =
          i < 0 || i >= frame.w || j < 0 || j >= frame.h
            ? 0
            : 255 - frame.pixels[frame.w * j + i];
        maximum = Math.max(maximum, pixel);
        view[42 * r + c] = pixel;
      }
    if (maximum < 48) return { title: null, score: 0, runner: 0, x: u, y: v };
    samples(view, query);
    w.propose(thumb.byteOffset, n, query.byteOffset, items.byteOffset);
    const choices = [...new Set(items)].sort((a, b) => a - b);
    items.set(choices);
    w.locate(
      view.byteOffset,
      library.byteOffset,
      items.byteOffset,
      choices.length,
      values.byteOffset,
    );
    let best = -2,
      winner = -1,
      pos = -1,
      runner = 0;
    for (let i = 0; i < choices.length; i++)
      if (values[i * 2] > best) {
        best = values[i * 2];
        winner = choices[i];
        pos = values[i * 2 + 1];
      }
    for (let i = 0; i < choices.length; i++)
      if (names[choices[i]] !== names[winner])
        runner = Math.max(runner, values[i * 2]);
    const ok = !aliases.has(winner) && best >= 0.82 && best - runner >= 0.017;
    return {
      title: ok ? names[winner] : null,
      score: best,
      runner,
      serif: !!serif[winner],
      x: u + (pos % 15) - 7,
      y: v + Math.floor(pos / 15) - 7,
      nominees: choices.length,
    };
  }
  function infer(image) {
    const layout = unroll(image),
      frame = forward(layout.input),
      order = align(frame);
    const raw = Array.from({ length: 256 }, (_, i) => frame[10 * i + 7]);
    const weights = normalizeScores(raw),
      ranks = raw.map((_, i) => i).sort((a, b) => weights[b] - weights[a]);
    const pool = new Map(),
      points = [];
    let title = null,
      lower = 0,
      where = null;
    for (const i of ranks.slice(0, 4)) {
      const u = 8 * i + 4 + 8 * frame[10 * i + 8],
        v = 16 + 8 * frame[10 * i + 9];
      const xy = project(layout, u, v),
        location = xy ? focus(layout.frame, ...xy) : null;
      const mass = weights[i];
      points.push({ frame: i, mass, u, v, xy, location });
      if (!location?.title) continue;
      const name = location.title;
      const total = (pool.get(name) || 0) + mass;
      pool.set(name, total);
      lower = Math.max(lower, total + order.mass - 1);
      if (total + order.mass > 1.5 + 1e-10) {
        title = name;
        where = points.find((q) => q.location?.title === title).location;
        break;
      }
    }
    return {
      title,
      points,
      where,
      lower,
      order: {
        ...order,
        captions: order.codes.map((i) => atlas.captions[i - 1]),
      },
      layout,
    };
  }
  return {
    infer,
    forward,
    font,
    captions: atlas.captions,
    parameters: info.parameters,
    templates: n,
  };
}

function normalizeScores(x) {
  const b = Math.max(...x),
    v = x.map((k) => Math.exp(k - b)),
    z = v.reduce((s, k) => s + k, 0);
  return v.map((k) => k / z);
}
const strings = [[]],
  prior = [0],
  last = [0];
for (let i = 0; i < strings.length; i++) {
  const s = strings[i];
  if (s.length < 3)
    for (let j = 1; j <= 6; j++)
      if (!s.includes(j)) {
        strings.push([...s, j]);
        prior.push(i);
        last.push(j);
      }
}
export function align(frames) {
  // Keep separate masses for paths ending in blank and in a visible caption.
  const m = strings.length,
    a = new Float64Array(m),
    b = new Float64Array(m);
  a[0] = 1;
  for (let t = 0; t < frames.length; t += 10) {
    const row = normalizeScores(Array.from(frames.subarray(t, t + 7)));
    for (let i = m - 1; i >= 0; i--) {
      const p = prior[i];
      const total = a[i] + b[i];
      b[i] = i === 0 ? 0 : (b[i] + a[p] + b[p]) * row[last[i]];
      a[i] = row[0] * total;
    }
  }
  let best = 0,
    mass = -1,
    accounted = 0;
  for (let i = 0; i < m; i++) {
    const x = a[i] + b[i];
    accounted += x;
    if (x > mass) {
      mass = x;
      best = i;
    }
  }
  return {
    codes: strings[best],
    mass,
    unlisted: Math.max(0, 1 - accounted),
    confident: mass > 0.5 + 1e-10,
  };
}

export async function openBook(raw) {
  const { info, block } = bundle(raw);
  const labels = new Map();
  for (const [k, row] of Object.entries(info.labels)) {
    const tile = block(row.tile);
    requireThat(tile.length === 192 * 32 && (await sha(tile)) === k);
    labels.set(k, { text: row.label, pixels: tile });
  }
  const entries = new Map(Object.entries(info.pages));
  let n = 0;
  for (const page of entries.values())
    for (const slot of page) {
      n += slot.credit.length;
      requireThat(labels.has(slot.key) && slot.ink[1] === 128 * 128);
      for (const credit of slot.credit)
        requireThat(
          credit.page.startsWith("https://commons.wikimedia.org/wiki/File:"),
        );
    }
  requireThat(entries.size === 1628 && n === 3476);
  function bind(result) {
    const page = entries.get(result.title);
    if (!page)
      return { status: result.title ? "title_absent" : "uncertain", marks: [] };
    if (!result.order.confident) return { status: "uncertain", marks: [] };
    if (!result.order.captions.length) return { status: "empty", marks: [] };
    const marks = [];
    for (const k of result.order.captions) {
      // Slot keys are digests of the actual fixed apertures, verified when opening.
      const slots = page.filter((row) => row.key === k);
      if (slots.length !== 1) return { status: "unavailable", marks: [] };
      const slot = slots[0];
      const img = { w: 128, h: 128, pixels: block(slot.ink) };
      marks.push({
        label: labels.get(k).text,
        credit: slot.credit,
        digest: slot.digest,
        image: img,
      });
    }
    return { marks, status: "complete" };
  }
  return { labels, entries, bind };
}

export async function answer(engine, book, codec, image) {
  const start = performance.now();
  const decision = engine.infer(image),
    result = book.bind(decision);
  const cells = result.marks.map((m) => rgba(m.image));
  const packet = cells.length ? await codec.pack(cells) : null;
  if (packet) {
    const recovered = await codec.open(packet);
    requireThat(
      recovered.cells.length === result.marks.length &&
        result.marks.every((m, i) => recovered.cells[i].sha === m.digest),
      "Drawing packet failed round trip",
    );
  }
  return { decision, ...result, packet, ms: performance.now() - start };
}
