// One contiguous tape. The discarded optical slice of the common download
// never enters the kernel. The shared language body enters exactly once.
async function completeReader(
  base,
  decompressed,
  spec,
  wasm,
  coefficients,
  digest,
  decoder,
) {
  const fail = () => {
    throw Error("Incomplete visual model update.");
  };
  if (base.sha !== decompressed.base) fail();
  const bytes = decodeLayer(decompressed.bytes);
  if (
    bytes.length !== decompressed.size ||
    (await digest(bytes)) !== decompressed.sha ||
    !(decompressed.raw > 24 && decompressed.raw < 16 * 1024 * 1024)
  )
    fail();
  const body = new Uint8Array(decompressed.raw);
  const reader = new Blob([bytes])
    .stream()
    .pipeThrough(new DecompressionStream("gzip"))
    .getReader();
  let cur = 0;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      if (cur + value.byteLength > body.length) fail();
      body.set(value, cur);
      cur += value.byteLength;
    }
  } finally {
    await reader.cancel();
  }
  const [conf, code, eye, tail] = new Uint32Array(body.buffer, 8, 4);
  if (
    cur !== body.length ||
    24 + conf + code + eye + tail !== cur ||
    decoder.decode(body.slice(0, 8)) !== "EQLINK01"
  )
    fail();
  let i = 24;
  const read = (n) => body.subarray(i, (i += n));
  const x = JSON.parse(decoder.decode(read(conf))),
    binary = read(code),
    lens = read(eye),
    extra = read(tail);
  const shared = coefficients.subarray(x.old);
  if (
    x.raw !== spec.weightSha ||
    (await digest(wasm)) !== x.before ||
    (await digest(binary)) !== x.compiled ||
    (await digest(shared)) !== x.language
  )
    fail();
  const newWeights = new Uint8Array(eye + shared.byteLength + tail);
  newWeights.set(lens);
  newWeights.set(shared, eye);
  newWeights.set(extra, eye + shared.byteLength);
  if ((await digest(newWeights)) !== x.weights || x.end !== 386) fail();
  const alphabet = Array.from(spec.alphabet).concat(x.forms);
  const mapped = Array.from(alphabet, (_, i) => (i < 8287 ? i : 95));
  for (const [k, u] of x.aliases) mapped[k] = u;
  const frame = spec.frame.concat(new Array(8192).fill(-1));
  for (let j = 0; j < x.borrowed.length; j++) {
    const k = x.borrowed[j];
    if (
      k < 8288 ||
      k >= frame.length ||
      frame[k] !== -1 ||
      frame[k - 8192] !== mapped[8287 + j]
    )
      fail();
    frame[k] = 8287 + j;
  }
  if (x.borrowed.length !== x.forms.length || alphabet.length !== 10121) fail();
  const layout = {
    ...spec,
    tensors: x.tensors,
    weightBytes: newWeights.byteLength,
    weightSha: x.weights,
    arena: x.arena,
    alphabet: alphabet.join(""),
    frame,
    supportEnd: x.end,
  };
  const kernel = readerKernels(binary, layout, newWeights);
  return { kernel, layout, mapped };
}
function decodeLayer(data) {
  const raw = atob(data),
    arr = new Uint8Array(raw.length);
  for (let j = 0; j < raw.length; j++) arr[j] = raw.charCodeAt(j);
  return arr;
}
