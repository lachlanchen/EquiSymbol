// Camera choice applies to both fields. Text and saved glyphs need no picture.
Object.assign(en, {
  letterSetting: "Camera and layout",
  letterCamera: "Accented Latin print · experimental",
  letterHint:
    "Use horizontal text in German, Spanish or Vietnamese. Check accents against the original ink. You can also type or reopen a saved glyph stream.",
});
Object.assign(zh, {
  letterSetting: "识读方式与版式",
  letterCamera: "带附加符号的拉丁字母 · 实验版",
  letterHint:
    "适用于横排德语、西班牙语和越南语。请对照原图核对附加符号。也可以直接输入文字或打开已保存的字形流。",
});
const letters = tag("option");
letters.value = "letters";
letters.dataset.i = "letterCamera";
layoutChoice.append(letters);
layoutChoice.parentElement.querySelector("span").dataset.i = "letterSetting";
function choose() {
  const available =
    mode() === "read" || (mode() === "answer" && readerChoice.value === "page");
  letters.disabled = !available;
  if (!available && layoutChoice.value === letters.value)
    layoutChoice.value = "rows";
  ordinarySettings();
  scriptMode();
  if (layoutChoice.value === letters.value) {
    scriptChoice.parentElement.hidden = true;
    $("tip").textContent = t("letterHint");
  }
}
readerChoice.addEventListener("change", choose);
