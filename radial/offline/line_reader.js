// Used only by the learned camera. Only the shared press is retained
// outside the writer closure. The line model initializes on demand.
const LineReader = (() => {
  let press,
    net = null;
  return Object.freeze({
    reset(atlas) {
      press = atlas;
      net = null;
    },
    async load(data) {
      if (!net)
        net = await LineScan.restore(await PenEngine.unpack(data), press);
      return true;
    },
    scan({ page, view, audit }) {
      if (!net) throw Error("Load the page reader first");
      return net.scan(page, view, audit);
    },
  });
})();
