/* Shared SIMD runtime. This function is serialised into an isolated Web Worker. */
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
  const strip = view(Uint16Array, 1, 960);
  const frame = view(Uint16Array, 8, 384);
  const out = view(Float32Array, 10, 12);

  function photograph(plane) {
    const n = plane.length / 32;
    input.set(plane);
    const t = api.camera(n);
    if (!t || points[0] !== spec.eyeEnd) fail("Invalid image tape");
    return frame.slice(0, t);
  }

  function locate(page, question) {
    const q = question.length,
      n = page.length + q;
    if (!q || !page.length || n > 960)
      fail("Use 1 to 960 marks in the question and page together.");
    strip.set(question);
    strip.set(page, q);
    if (!api.read(q, n, 0, page.length) || points[1] !== spec.bodyEnd)
      fail("Invalid visual field.");
    const [first, end, logMass] = out;
    if (
      !(
        Number.isInteger(first) &&
        Number.isInteger(end) &&
        first >= 0 &&
        first < end &&
        end <= page.length &&
        end - first <= 96 &&
        Number.isFinite(logMass) &&
        logMass <= 0.00001
      )
    )
      fail("No valid answer interval.");
    return { first, end, logMass, runs: points[2] };
  }
  return { photograph, locate };
}
