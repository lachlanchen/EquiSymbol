// A dedicated switch for alternating type and original marks. Never use it
// implicitly for a normal question or an automatic reference request.
const alphabetBox = node("label", "");
const alphabetCheck = node("input", "");
alphabetCheck.type = "checkbox";
alphabetCheck.id = "alphabet";
const alphabetLabel = node("span", "");
alphabetBox.append(alphabetCheck, alphabetLabel);
alphabetBox.hidden = true;
$("bookbox").after(alphabetBox);
alphabetCheck.addEventListener("change", controls);

function alphabetActive() {
  return ui.mode === "illustrate" && ui.arm === "original" &&
    Boolean(ui.model?.alphabet) && alphabetCheck.checked;
}

function alphabetControls() {
  alphabetBox.hidden = ui.mode !== "illustrate" ||
    ui.arm !== "original" || !ui.model?.alphabet;
  if (alphabetBox.hidden) return;
  const name = ui.model.alphabet.frame === "page" ? "Page" : "Index";
  alphabetLabel.textContent = lang(
    "Mix words and original marks · " + name + " (experimental)",
    "文字与原样字形混写 · " + name + "（实验）"
  );
  if (alphabetActive()) {
    $("hint").textContent = lang("Quote in the requested order. Up to 96 writing steps.",
      "按提问中的顺序生成图文。最多写 96 步。");
  }
}
