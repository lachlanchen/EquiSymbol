async function openReader(payload, expected) {
  if (payload.byteLength !== expected.size)
    throw Error("Incomplete model file.");
  const digest = async (buf) =>
    Array.from(
      new Uint8Array(await crypto.subtle.digest("SHA-256", buf)),
      (i) => i.toString(16).padStart(2, "0"),
    ).join("");
  if ((await digest(payload)) !== expected.sha)
    throw Error("Model file did not match its published digest.");
  const data = new Uint8Array(expected.raw);
  const chunks = new Blob([payload])
    .stream()
    .pipeThrough(new DecompressionStream("gzip"))
    .getReader();
  let n = 0;
  try {
    for (;;) {
      const { done, value } = await chunks.read();
      if (done) break;
      if (n + value.length > data.length)
        throw Error("Invalid decompressed model length.");
      data.set(value, n);
      n += value.length;
    }
  } finally {
    await chunks.cancel();
  }
  const sizes = new Uint32Array(data.buffer, 8, 4);
  const decoder = new TextDecoder("utf-8", { fatal: true });
  if (
    decoder.decode(data.subarray(0, 8)) !== "EQBOOK01" ||
    data.length !== n ||
    sizes.reduce((a, x) => a + x, 24) !== n
  )
    throw Error("Unexpected model.");
  const [config, program, tiles, weights] = sizes;
  let cursor = 24;
  const take = (length) => data.slice(cursor, (cursor += length));
  const spec = JSON.parse(decoder.decode(take(config)));
  const wasm = take(program);
  const atlas = take(tiles);
  const coefficients = data.subarray(cursor);
  if (
    weights !== spec.weightBytes ||
    (await digest(coefficients)) !== spec.weightSha
  )
    throw Error("The model contains incomplete tensors.");
  const kernel = readerKernels(wasm, spec, coefficients);
  const wire = glyphPackets(spec, atlas);
  const book = createBook(kernel, wire);
  return { kernel, wire, book };
}
