// The published language path stays byte-exact. One optional optical
// update can be used with the same base file, including offline.
async function addForms(
  base,
  expected,
  addition,
  pin,
  camera,
  decoder,
  digest,
) {
  if (
    !addition ||
    !pin ||
    addition.byteLength !== pin.size ||
    (await digest(addition)) !== pin.sha ||
    pin.raw > 16 << 20
  )
    throw Error("Incomplete script extension.");
  const data = new Uint8Array(pin.raw);
  const chunks = new Blob([addition])
    .stream()
    .pipeThrough(new DecompressionStream("gzip"))
    .getReader();
  let n = 0;
  try {
    for (;;) {
      const { done, value } = await chunks.read();
      if (done) break;
      if (n + value.length > data.length)
        throw Error("Oversize script extension.");
      data.set(value, n);
      n += value.length;
    }
  } finally {
    await chunks.cancel();
  }
  const sizes = new Uint32Array(data.buffer, 8, 4);
  if (
    decoder.decode(data.subarray(0, 8)) !== "EQFORK01" ||
    n !== data.length ||
    sizes.reduce((a, b) => a + b, 24) !== n ||
    sizes[3] !== 0
  )
    throw Error("Wrong script extension.");
  let offset = 24;
  const take = (length) => data.subarray(offset, (offset += length));
  const info = JSON.parse(decoder.decode(take(sizes[0])));
  const program = take(sizes[1]),
    weights = take(sizes[2]);
  if (
    info.base !== expected.sha ||
    info.body !== base.spec.weightSha ||
    info.weightSha !== (await digest(weights)) ||
    info.eyeEnd !== base.spec.eyeEnd ||
    info.forms.length !== info.borrowed.length
  )
    throw Error("This extension needs its matching reader.");
  const old = Array.from(base.spec.alphabet);
  const alphabet = old.concat(info.forms);
  const lang = Array.from(alphabet, (_, i) => (i < old.length ? i : 95));
  const mapped = lang.slice();
  const frame = base.spec.frame.slice();
  const invalid = () => {
    throw Error("Invalid form address.");
  };
  if (
    old.length !== 8287 ||
    frame.length !== 8288 ||
    new Set(alphabet).size !== alphabet.length
  )
    invalid();
  for (const [key, id] of info.aliases) {
    if (
      key < 96 ||
      key >= alphabet.length ||
      id < 96 ||
      id >= old.length ||
      !Number.isInteger(key) ||
      !Number.isInteger(id)
    )
      invalid();
    mapped[key] = id;
  }
  if (camera) {
    frame.push(...new Array(8192).fill(-1));
    info.borrowed.forEach((k, i) => {
      if (
        k < 8288 ||
        k >= frame.length ||
        frame[k] !== -1 ||
        frame[k - 8192] !== mapped[old.length + i]
      )
        invalid();
      frame[k] = old.length + i;
    });
  }
  const spec = { ...base.spec, alphabet: alphabet.join(""), frame };
  if (!camera) return { ...base, spec, lang, mapped };
  const optical = base.spec.tensors.filter(([id]) => id < 100);
  const language = base.spec.tensors.slice(optical.length);
  const prev = optical.reduce((n, [, size]) => n + size, 0);
  const body = base.coefficients.subarray(prev);
  if (
    language[0][0] !== 100 ||
    info.tensors.length !== optical.length ||
    info.language !== (await digest(body))
  )
    invalid();
  const all = new Uint8Array(weights.length + body.length);
  all.set(weights);
  all.set(body, weights.length);
  spec.tensors = info.tensors.concat(language);
  spec.weightBytes = all.length;
  delete spec.weightSha;
  return { spec, wasm: program, coefficients: all, lang, mapped };
}
