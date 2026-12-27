// Each extra reading begins from the currently visible question and source.
const toolsButton = node("button", "reading-action");
toolsButton.id = "read_detail";
toolsButton.type = "button";
toolsButton.hidden = true;
$("send").before(toolsButton);
toolsButton.onclick = () => run(() => submit(toolsButton.dataset.task));

function readingControls() {
  const detail = Boolean(ui.source && ui.mode === "ask");
  const named = !ui.source && ui.mode === "illustrate" && enableNames;
  toolsButton.hidden = !(detail || named);
  if (toolsButton.hidden) return;
  toolsButton.dataset.task = detail ? "detail" : "named";
  toolsButton.textContent = detail ? lang("Fine print", "读小字") : lang("Named forms", "按名取图");
  toolsButton.title = detail
    ? lang("Read a dense page with Ink at higher resolution. Starts a fresh reading.", "切换到高分辨率 Ink 阅读图表或小字，仅使用本次问题与原图。")
    : lang("Ask for up to three forms of one character in order. Returns just the drawings from the public atlas.", "按提问顺序提取同一汉字的甲骨文、金文或篆文。仅返回公共图册原图。");
}

function toolRequest(action, body) {
  if (!action) return body;
  const q = asPassage(body);
  if (action === true) return q;
  q.op = action;
  if (action === "detail") q.limit = body.limit;
  return q;
}

function matchProblem(data) {
  if (data.mode !== "named")
    return lang("No matching entry for this reading.", "图册中未匹配到该条目。") + " " + data.status;
  switch (data.status) {
    case "empty":
    case "uncertain":
      return lang("I could not read a clear list of forms. Name one to three distinct forms in order.", "未能读出明确的字形列表。请依次列出一至三种不同的字形。");
    case "unavailable":
      return lang("The selected entry lacks an unambiguous match for every requested form.", "所选条目无法为每一种请求的字形找到唯一对应的原图。");
    default:
      return lang("I could not open a matching character in the public atlas.", "未能在公共图册中找到相应的汉字。");
  }
}

function showOrigin(out, result) {
  const bar = node("div", "mark-origin");
  const description = result.aligned.map(row => result.trace.sheet.entries[row.number - 1].label);
  const subject = result.trace.sheet.title;
  bar.append(node("b", "", subject), node("span", "", description.join(" → ")));
  out.append(bar);
}
