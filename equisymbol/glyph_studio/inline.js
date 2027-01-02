// A mark without a character code can still occupy its place in a sentence.
// Keep the original packet, candidate sequence and plain-text downloads intact.
(() => {
  function showInline() {
    const doc =
      report?.trace.operation === "read" ? report?.source : report?.answer;
    const line = $("result").querySelector(".draft");
    if (!line || !doc?.marks || !doc.anonymous || doc.anonymous > 128) return;
    const letters = Array.from(doc.text),
      boxes = doc.read_boxes;
    if (!boxes || letters.length !== doc.cells || boxes.length !== doc.cells)
      return;
    const sheet = new Image();
    sheet.onload = () => {
      if (!line.isConnected) return;
      const value = document.createDocumentFragment();
      for (let [i, mark] of letters.entries()) {
        if (mark !== "\ufffc" && mark !== "\ufffd") {
          value.append(mark);
          continue;
        }
        const [x, y, r, b] = boxes[i];
        if (
          x < 0 ||
          y < 0 ||
          r <= x ||
          b <= y ||
          r > sheet.width ||
          b > sheet.height
        )
          return;
        const cv = tag("canvas"),
          w = r - x,
          h = b - y;
        cv.width = w;
        cv.height = h;
        cv.getContext("2d").drawImage(sheet, x, y, w, h, 0, 0, w, h);
        cv.style.height = (doc.cells === 1 ? 4 : 1.25) + "em";
        cv.style.maxWidth = "100%";
        cv.style.objectFit = "contain";
        cv.style.verticalAlign = doc.cells === 1 ? "middle" : "-.18em";
        cv.style.marginInline = ".06em";
        cv.setAttribute("role", "img");
        cv.setAttribute("aria-label", t("unnamed") + " " + (i + 1));
        cv.textContent = "◻";
        value.append(cv);
      }
      line.replaceChildren(value);
    };
    sheet.src = preview(doc.marks);
  }
  new MutationObserver(showInline).observe($("result"), { childList: true });
})();
