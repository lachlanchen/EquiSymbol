// An optional small alphabet on the same desk. The two layers travel together.
Object.assign(en, {
  keepObjects: "Write with fields and drawings",
  itemHow:
    "One English message, up to 240 marks. Fields such as %s keep their original shapes when the writer uses them.",
  insertDrawing: "Add small drawings",
  imageHow:
    "Optional. Insert {1}, {2} and so on where you want each picture. Use PNG, WebP or JPEG up to 512 px on a side.",
  detach: "Remove drawings",
  tooMany: "Choose up to eight files, at most 4 MiB together.",
  wrongInput:
    "Type a message to attach drawings, or remove the attachments to use your saved page.",
  whatKept: "Source items → answer",
  verifyItems: "Check the fields against your source before using a draft.",
  cautionItems:
    "The returned items differ from the source. Check for changed, missing or repeated items.",
  noneItems: "none",
  missingItems: "Add a number in braces for each picture.",
});
Object.assign(zh, {
  keepObjects: "保留字段和图形",
  itemHow:
    "输入一条不超过 240 个字符的英文短句。模型写出 %s 等字段时沿用原图。",
  insertDrawing: "添加小图",
  imageHow:
    "可选。在需要插图的位置输入 {1}、{2} 等。支持每边不超过 512 像素的 PNG、WebP 或 JPEG。",
  detach: "移除小图",
  tooMany: "最多选择八个文件，合计不超过 4 MiB。",
  wrongInput: "请在文字中插图。如需打开已有页面，请先移除插图。",
  whatKept: "原文项目 → 译文项目",
  verifyItems: "使用译稿前请核对字段与原文。",
  cautionItems: "译文中的项目和原文不同。请检查改写、遗漏或重复。",
  noneItems: "无",
  missingItems: "请为每张小图填写一个带花括号的序号。",
});
const keepBox = tag("div");
const itemControl = tag("input");
const itemLabel = tag("label");
const attachments = tag("input");
const attachPanel = tag("div");
const previewItems = tag("div");
const localized = (kind, id, css) => {
  const el = tag(kind, t(id), css);
  el.dataset.i = id;
  return el;
};
itemControl.type = "checkbox";
itemControl.id = "keepObjects";
itemLabel.append(itemControl, localized("span", "keepObjects"));
attachments.id = "smallDrawings";
attachments.type = "file";
attachments.hidden = true;
attachments.multiple = true;
attachments.accept = "image/png,image/jpeg,image/webp";
const insert = localized("button", "insertDrawing", "line");
const detach = localized("button", "detach", "line");
insert.id = "addDrawing";
insert.onclick = () => attachments.click();
detach.hidden = true;
attachPanel.append(
  localized("p", "itemHow", "note"),
  insert,
  attachments,
  detach,
  previewItems,
  localized("p", "imageHow", "note"),
);
keepBox.append(itemLabel, attachPanel);
$("tip").after(keepBox);
function refreshItems() {
  keepBox.hidden = mode() !== "translate";
  attachPanel.hidden = !itemControl.checked;
}
const chooseBeforeItems = choose;
choose = () => {
  chooseBeforeItems();
  refreshItems();
};
itemControl.onchange = () => {
  reset();
  refreshItems();
};
let inlineLinks = [];
function clearItems() {
  for (const link of inlineLinks) URL.revokeObjectURL(link);
  inlineLinks = [];
  previewItems.replaceChildren();
  detach.hidden = true;
}
function removeItems() {
  clearItems();
  attachments.value = "";
  reset();
}
$("clear").addEventListener("click", removeItems);
detach.onclick = removeItems;
attachments.onchange = () => {
  reset();
  clearItems();
  const group = Array.from(attachments.files);
  if (group.length > 8 || group.reduce((a, v) => a + v.size, 0) > 4 << 20) {
    removeItems();
    failure(Error(t("tooMany")));
    return;
  }
  detach.hidden = !group.length;
  for (const [i, file] of group.entries()) {
    const token = "{" + (i + 1) + "}";
    const preview = tag("img");
    preview.width = 34;
    preview.height = 34;
    preview.alt = file.name;
    const src = URL.createObjectURL(file);
    inlineLinks.push(src);
    preview.src = src;
    const b = tag("button", token + " ", "line");
    b.append(preview);
    b.onclick = () => {
      if (p.words.hidden || $("pType").value !== "text")
        return failure(Error(t("wrongInput")));
      p.words.setRangeText(
        token,
        p.words.selectionStart,
        p.words.selectionEnd,
        "end",
      );
      p.words.focus();
      reset();
    };
    previewItems.append(b);
  }
};
async function itemInput(enabled) {
  const page = p.build();
  if (!enabled || attachments.files.length === 0) return page;
  if (page.kind !== "text") throw Error(t("wrongInput"));
  const images = [];
  for (const [index, file] of Array.from(attachments.files).entries()) {
    if (!page.value.includes("{" + (index + 1) + "}"))
      throw Error(t("missingItems"));
    images.push({ kind: "file", value: await b64(file) });
  }
  const r = await fetch("/inline", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-EquiSymbol": document.querySelector("meta[name=local]").content,
    },
    body: JSON.stringify({ text: page.value, images }),
  });
  if (!r.ok) throw Error(t("restart"));
  const data = await r.json();
  if (data.error) throw Error(data.error);
  return data;
}
function itemReport(tr) {
  const pretty = (ids) =>
    ids.map((i) => String(i + 1)).join(" · ") || t("noneItems");
  const line = tag(
    "p",
    t("whatKept") + "   " + pretty(tr.sent) + " → " + pretty(tr.returned),
    "note",
  );
  line.id = "temporaryReport";
  $("detail").prepend(line);
  if (!tr.consistent) $("status").textContent = t("attention");
  $("warnings").append(
    tag(
      "p",
      t(tr.consistent ? "verifyItems" : "cautionItems"),
      tr.consistent ? "note" : "warn",
    ),
  );
}
refreshItems();
