// No browser storage and no network access. Requests are processed in order.
let visualModel;
async function handle({ id, op, args }) {
  const send = (value) => postMessage({ id, value });
  try {
    if (op === "load") {
      const started = performance.now();
      visualModel = await PenEngine.load(await PenEngine.unpack(args));
      send({ ms: performance.now() - started, sha256: args.sha256 });
      return;
    }
    if (!visualModel) throw Error("Load the writer first");
    if (op === "prepare") return send(visualModel.view(args));
    if (op === "read") return send(visualModel.read(args));
    if (op === "observe") return send(visualModel.observe(args));
    if (op === "write") {
      const { question, options } = args;
      if (options.progress)
        options.progress = (event) => postMessage({ id, event });
      send(visualModel.generate(question, options));
      return;
    }
    if (op === "clear") {
      visualModel.clear();
      send(true);
      return;
    }
    throw Error("Unknown operation");
  } catch (e) {
    postMessage({ id, error: e.message || String(e) });
  }
}
let queue = Promise.resolve();
onmessage = ({ data }) => {
  queue = queue.then(() => handle(data));
};
