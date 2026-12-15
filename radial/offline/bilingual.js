// One observation is sufficient for every weight set. Redaction gives
// the question a fresh identity, even if a blank appears in the passage.
const PocketPanel = (() => {
  const names = Object.freeze(["original", "more", "together"]);
  function hide({ ink, ids, q }) {
    if (
      !(ink instanceof Uint8Array) ||
      !(ids instanceof Int32Array) ||
      !Number.isInteger(q) ||
      q < 1 ||
      q >= ids.length ||
      ids.length > 960 ||
      ink.length % 256
    )
      throw new Error("Invalid observation");
    const order = new Int32Array(ids.length);
    const map = new Map();
    for (let j = q; j < ids.length; j++) {
      const k = ids[j];
      if (k < 0 || (k + 1) * 256 > ink.length) throw new Error("Invalid cell");
      if (!map.has(k)) map.set(k, map.size + 1);
      order[j] = map.get(k);
    }
    const pixels = new Uint8Array(256 * (map.size + 1));
    for (const [k, i] of map) pixels.set(ink.subarray(k * 256, (k + 1) * 256), i * 256);
    return { ink: pixels, ids: order, q };
  }
  async function load(data) {
    const entries = {};
    const hashes = new Set();
    for (const name of names) {
      const raw = data.arms[name];
      if (!raw || raw.format !== "f32" || raw.parameters !== 381666 || hashes.has(raw.data_sha256))
        throw new Error("Expected three distinct models");
      hashes.add(raw.data_sha256);
      const engine = await PocketEngine.restore({
        ...raw,
        kernel: data.kernel,
        kernel_sha256: data.kernel_sha256,
      });
      entries[name] = Object.freeze({
        engine,
        data_sha256: raw.data_sha256,
        weights: raw.weights,
        format: raw.format,
      });
    }
    return Object.freeze(entries);
  }
  return Object.freeze({ names, load, hide });
})();
