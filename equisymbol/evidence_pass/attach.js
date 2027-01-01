// The model, added weights and executable module all have pinned digests.
async function attachEvidence(base, expected, bytes, pin, decoder, digest) {
  const fail = () => {
    throw Error("Unrecognized support model.");
  };
  if (
    !pin ||
    bytes.byteLength !== pin.size ||
    pin.size > 3000000 ||
    (await digest(bytes)) !== pin.sha
  )
    fail();
  if (!(pin.raw > 24 && pin.raw < 3000000)) fail();
  const cursor = new Blob([bytes])
    .stream()
    .pipeThrough(new DecompressionStream("gzip"))
    .getReader();
  const data = new Uint8Array(pin.raw);
  let n = 0;
  try {
    for (;;) {
      const { done, value } = await cursor.read();
      if (done) break;
      if (n + value.length > data.length) fail();
      data.set(value, n);
      n += value.length;
    }
  } finally {
    await cursor.cancel();
  }
  const [meta, program, size, version] = new Uint32Array(data.buffer, 8, 4);
  if (
    n !== data.length ||
    decoder.decode(data.subarray(0, 8)) !== "EQSURE01" ||
    24 + meta + program + size !== n ||
    version !== 1
  )
    fail();
  const cfg = JSON.parse(decoder.decode(data.subarray(24, 24 + meta)));
  const code = data.slice(24 + meta, 24 + meta + program);
  const weights = data.subarray(24 + meta + program);
  if (
    cfg.base !== expected.sha ||
    cfg.baseProgram !== (await digest(base.wasm)) ||
    cfg.coefficients !== (await digest(base.coefficients)) ||
    cfg.wasm !== (await digest(code)) ||
    cfg.weights !== (await digest(weights)) ||
    cfg.last !== 386 ||
    cfg.tensors.length !== 66 ||
    cfg.tensors.some(
      ([id, n, h], i) => id !== 320 + i || n < 1 || ![0, 1].includes(h),
    ) ||
    base.spec.bodyEnd > 320
  )
    fail();
  const all = new Uint8Array(base.coefficients.length + size);
  all.set(base.coefficients);
  all.set(weights, base.coefficients.length);
  const spec = {
    ...base.spec,
    supportEnd: cfg.last,
    tensors: base.spec.tensors.concat(cfg.tensors),
    weightBytes: all.length,
  };
  delete spec.weightSha;
  return { ...base, spec, coefficients: all, wasm: code };
}
