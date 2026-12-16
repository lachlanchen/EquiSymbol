// Authored demonstration files. They follow the ordinary upload route.
// Only the pictures travel with the document.
const paperSamples = (() => {
  const data = JSON.parse($("pen-sheets").textContent);
  function use(key) {
    if (!Object.hasOwn(data, key) || busy) return false;
    const raw = Uint8Array.from(atob(data[key]), (ch) => ch.charCodeAt(0));
    const sheet = new File([raw], key + ".png", { type: "image/png" });
    const items = new DataTransfer();
    items.items.add(sheet);
    $("question-file").files = items.files;
    $("whole").checked = false;
    removeSource();
    $("scanMode").value = "lines";
    $("withSource").open = false;
    mode("page");
    return true;
  }
  all("[data-scan-file]").forEach(
    (n) => (n.onclick = guard(() => use(n.dataset.scanFile))),
  );
  return { use };
})();
