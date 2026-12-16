// Same worker, same atlas. The comparison table stays compressed until requested.
const OpticalReview = (() => {
  "use strict";
  let atlas,
    optical = null;
  function reset(data) {
    atlas = data;
    optical = null;
  }
  async function load(text) {
    if (optical) return true;
    if (typeof text !== "string" || !globalThis.crypto?.subtle)
      throw Error(
        "Open the reader locally or over HTTPS to verify the visual index",
      );
    const sha = await crypto.subtle.digest(
      "SHA-256",
      new TextEncoder().encode(text),
    );
    const hash = Array.from(new Uint8Array(sha), (x) =>
      x.toString(16).padStart(2, "0"),
    ).join("");
    if (hash !== "__REVIEW_SHA__") throw Error("The visual index has changed");
    const files = await PenEngine.unpack(JSON.parse(text));
    optical = await OpticalCheck.system(files, atlas, __REVIEW_SIZE__);
    return true;
  }
  function measure(args) {
    if (!optical) throw Error("Missing the visual index");
    const direct = LineReader.scan({ ...args, view: "flat" });
    const reading = optical.refine(direct);
    for (const h of reading.hits)
      if (h.slot !== h.initial) h.firstPicture = direct.cells[h.position];
    return reading;
  }
  return Object.freeze({ reset, load, measure });
})();
