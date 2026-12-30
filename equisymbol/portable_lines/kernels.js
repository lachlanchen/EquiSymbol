/* Disk edition. This function is serialised into an isolated Web Worker. */
function readerKernels(wasm, spec, bytes) {
  const fail = (message) => {
    throw Error(message);
  };
  const api = new WebAssembly.Instance(new WebAssembly.Module(wasm)).exports;
  const memory = api.memory.buffer;
  function view(cls, k, count) {
    const address = api.address(k);
    if (!address) fail("Missing memory");
    return new cls(memory, address, count);
  }
  const fp = new Float32Array(65536);
  for (let j = 0; j < 65536; j++) {
    const m = j & 1023,
      e = (j >> 10) & 31;
    fp[j] =
      (j >= 32768 ? -1 : 1) *
      (e === 0 ? m * 2 ** -24 : (1024 + m) * 2 ** (e - 25));
  }
  let cursor = 0;
  for (const [id, size, half] of spec.tensors) {
    let dst = api.reserve(id, size * (1 + half));
    if (!dst || size <= 0 || cursor + size > bytes.length)
      fail("Parameter store is full or incomplete");
    if (half) {
      const src = new Uint16Array(
        bytes.buffer,
        bytes.byteOffset + cursor,
        size / 2,
      );
      const target = new Float32Array(memory, dst, size / 2);
      for (let i = 0; i < src.length; i++) target[i] = fp[src[i]];
    } else
      new Uint8Array(memory, dst, size).set(
        bytes.subarray(cursor, cursor + size),
      );
    cursor += size;
  }
  if (cursor !== bytes.length || cursor !== spec.weightBytes)
    fail("Incomplete weight stream");
  const points = view(Int32Array, 7, 3);
  const input = view(Uint8Array, 0, 32 * 1536);
  const strip = view(Uint8Array, 1, 960);
  const frame = view(Uint16Array, 8, 384);
  const out = view(Float32Array, 10, 12);
  const registry = new Map(Array.from(spec.alphabet, (c, i) => [c, i]));

  function photograph(plane) {
    const n = plane.length / 32;
    input.set(plane);
    const t = api.camera(n);
    if (!t || points[0] !== spec.eyeEnd) fail("Invalid image tape");
    return frame.slice(0, t);
  }

  function clip(keys, q, a, b) {
    strip.set(keys);
    if (
      !api.read(q, keys.length, a, b) ||
      points[1] !== spec.bodyEnd ||
      !out.every(Number.isFinite)
    )
      fail("Invalid field tape");
    return out.slice();
  }

  function question(passage, question) {
    const n = passage.length,
      q = question.length;
    if (n < 1 || n > 4096 || q < 1 || q > 256)
      fail("Supply 1–4096 page glyphs and 1–256 question glyphs.");
    const width = 960 - q,
      delta = Math.max(0, n - width);
    const count = Math.ceil(delta / (width - 191)) + 1;
    let origins = Array.from({ length: count }, (_, j) =>
      count === 1 ? 0 : Math.floor((j * delta) / (count - 1)),
    );
    const edges = [0];
    for (let i = 1; i < count; i++)
      edges.push(Math.floor((origins[i - 1] + width - 95 + origins[i]) / 2));
    edges.push(n);
    const rows = origins.map((a, i) => {
      const field = question.concat(passage.slice(a, a + width));
      const v = clip(field, q, edges[i] - a, edges[i + 1] - a);
      return { v, w: (edges[i + 1] - edges[i]) / n, a };
    });
    // Each mark owns precisely one start. The eight bank masses are shared.
    let total = 0,
      winner = -1,
      left = null,
      right = null,
      bank = null;
    let hi = -Infinity;
    for (const { v } of rows)
      for (let i = 3; i < 12; i++) hi = Math.max(hi, v[i]);
    const options = new Float64Array(8);
    for (const { v, w, a } of rows) {
      let z = w * Math.exp(v[3] - hi);
      total += z;
      let p = z * Math.exp(v[2]);
      if (p > winner) {
        winner = p;
        left = a + v[0];
        right = a + v[1];
      }
      for (let j = 0; j < 8; j++) options[j] += w * Math.exp(v[4 + j] - hi);
    }
    for (let j = 0; j < 8; j++) {
      total += options[j];
      if (options[j] > winner) {
        winner = options[j];
        left = right = null;
        bank = j;
      }
    }
    const answer = bank === null ? passage.slice(left, right) : spec.bank[bank];
    if (!answer.length || answer.length > 96 || !(total > 0 && winner > 0))
      fail("Invalid reading");
    return {
      answer,
      left,
      right,
      bank,
      views: count,
      posterior: winner / total,
    };
  }
  function text(keys) {
    return keys.map((x) => spec.alphabet[x] ?? "\uFFFC").join("");
  }
  function entered(s, limit) {
    let keys = [];
    for (let c of s.replace(/\r\n?|\n|\t/g, " ")) {
      const j = registry.get(c);
      if (j === undefined)
        fail(
          "The offline reader needs printable English. Use the full reader for other alphabets.",
        );
      keys.push(j);
    }
    if (!keys.length || keys.length > limit || keys.every((i) => !i))
      fail("Use 1–" + limit + " visible marks, including spaces.");
    return keys;
  }
  return { photograph, clip, question, text, entered, view };
}
