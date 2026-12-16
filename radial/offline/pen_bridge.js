// Public browser interface. A worker owns all weights, caching and inference.
const EquiSymbolWriter = (() => {
  "use strict";
  let next = 0,
    worker = null,
    ready = null;
  const live = new Map();
  const card = Object.freeze(
    JSON.parse(document.getElementById("pen-card").textContent),
  );
  function stop(reason = new DOMException("Writer stopped", "AbortError")) {
    if (worker) worker.terminate();
    worker = null;
    ready = null;
    for (const { reject } of live.values()) reject(reason);
    live.clear();
  }
  function request(op, args, onEvent) {
    const id = ++next;
    return new Promise((resolve, reject) => {
      live.set(id, { resolve, reject, onEvent });
      try {
        worker.postMessage({ op, id, args });
      } catch (err) {
        live.delete(id);
        reject(err);
      }
    });
  }
  function restore() {
    if (ready) return ready;
    const code = document.getElementById("pen-worker").textContent;
    const url = URL.createObjectURL(
      new Blob([code], { type: "text/javascript" }),
    );
    try {
      worker = new Worker(url, { name: "EquiSymbol visual writer" });
    } finally {
      URL.revokeObjectURL(url);
    }
    const instance = worker;
    worker.onerror = (e) => {
      if (worker === instance) stop(Error(e.message || "Worker failed"));
    };
    worker.onmessageerror = () => {
      if (worker === instance) stop(Error("Invalid worker reply"));
    };
    worker.onmessage = ({ data }) => {
      const task = live.get(data.id);
      if (!task) return;
      if (data.event) {
        try {
          task.onEvent(data.event);
        } catch (e) {
          live.delete(data.id);
          task.reject(e);
        }
        return;
      }
      live.delete(data.id);
      if (data.error) task.reject(Error(data.error));
      else task.resolve(data.value);
    };
    const payload = JSON.parse(document.getElementById("pen-data").textContent);
    ready = request("load", payload).catch((error) => {
      if (worker === instance) stop(error);
      throw error;
    });
    return ready;
  }
  async function call(op, args, progress) {
    const boot = restore();
    await boot;
    if (boot !== ready) throw new DOMException("Writer stopped", "AbortError");
    return request(op, args, progress);
  }
  function write(
    question,
    {
      source = null,
      maximum = 192,
      history = [],
      inspect = false,
      onEvent = null,
    } = {},
  ) {
    if (onEvent !== null && typeof onEvent !== "function")
      throw TypeError("Expected a callback");
    return call(
      "write",
      {
        question,
        options: { source, maximum, history, inspect, progress: !!onEvent },
      },
      onEvent,
    );
  }
  async function cut(blob, mode = "auto") {
    if (!["auto", "vertical", "horizontal", "mark"].includes(mode))
      throw Error("Unknown page layout");
    return PocketCamera.segment(await PocketCamera.from(blob), mode);
  }
  const prepare = (...parts) => call("prepare", parts);
  const read = (result) => call("read", result);
  const observe = (g) => call("observe", g);
  const clear = () => call("clear");
  const save = (cells) => PocketFrame.png(PocketFrame.sheet(cells));
  return Object.freeze({
    card,
    restore,
    prepare,
    observe,
    write,
    read,
    save,
    cut,
    clear,
    cancel: () => stop(),
  });
})();
window.EquiSymbolWriter = EquiSymbolWriter;
