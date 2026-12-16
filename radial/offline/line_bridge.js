// Inserted into the writer bridge. Keep one line reader per worker.
// A cancelled read must not restart the previous worker after decoding.
let lineJob = null,
  lineWorker = null;
async function scan(input, view = "lines", audit = false) {
  if (!["lines", "flat", "cuts", "geometry", "mark"].includes(view))
    throw Error("Unknown page view");
  if (typeof audit !== "boolean") throw Error("Expected a boolean audit flag");
  const boot = restore();
  await boot;
  const old = () => {
    if (boot !== ready) throw new DOMException("Reader stopped", "AbortError");
  };
  old();
  const page = input instanceof Blob ? await PocketCamera.from(input) : input;
  old();
  if (
    !page ||
    !(
      page.rgba instanceof Uint8Array || page.rgba instanceof Uint8ClampedArray
    ) ||
    !Number.isSafeInteger(page.width) ||
    !Number.isSafeInteger(page.height) ||
    page.width < 1 ||
    page.height < 1 ||
    page.width * page.height > 16000000 ||
    page.rgba.length !== 4 * page.width * page.height
  )
    throw Error("Expected a file or RGBA page");
  if (view === "mark" || view === "geometry" || PocketFrame.tagged(page))
    return PocketCamera.segment(page, view === "mark" ? "mark" : "auto");
  if (page.width * page.height > 8000000)
    throw Error("Use up to eight megapixels for horizontal print");
  if (!lineJob || lineWorker !== worker) {
    lineWorker = worker;
    const data = JSON.parse(document.getElementById("pen-lines").textContent);
    const job = request("line-load", data);
    lineJob = job;
    job.catch(() => {
      if (lineJob === job) lineJob = null;
    });
  }
  await lineJob;
  old();
  const { width, height, rgba } = page;
  return request("measure", { page: { width, height, rgba }, view, audit });
}
