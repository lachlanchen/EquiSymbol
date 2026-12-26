// The photograph and pasted passage both use the existing source slot.
function spanControls() {
  const button = $("read_span");
  if (!button) return;
  button.hidden = !(ui.source && ui.mode === "ask");
  button.textContent = lang("Find answer", "原文作答");
  button.title = lang("Plane · Read the passage and question on one sheet. This starts a fresh reading.", "Plane · 合并短文和问题，在同一页阅读。仅使用本次输入。");
  $("paste_page").textContent = lang("Paste text", "粘贴短文");
}

function asPassage(payload) {
  const body = { op: "passage" };
  if (payload.input) body.input = payload.input;
  else if (payload.caption) body.caption = payload.caption;
  return body;
}

function showSheet(out, reading, urls) {
  const pane = node("details", "reading-page");
  pane.append(node("summary", "", lang("See the passage and question together", "查看原文和问题合成的页面")));
  picture(pane, reading.view, "Reading view");
  const tools = node("div", "tools");
  saved(tools, urls, "sheet.png", lang("Original sheet", "原页"), reading.page, "image/png");
  saved(tools, urls, "view.png", lang("Reading view", "阅读页面"), reading.view, "image/png");
  saved(tools, urls, "decisions.eqg", lang("Writing steps", "书写过程"), reading.decisions, "application/octet-stream");
  pane.append(tools);
  out.append(pane);
}

{
  const dialog = node("dialog", "paste-paper");
  const label = node("label");
  const entry = node("textarea");
  const paste = node("button");
  const read = node("button");
  const cancel = node("button");
  const apply = node("button");
  const notice = node("p", "problem");
  entry.maxLength = 8192;
  entry.id = "passage_text";
  entry.dir = "auto";
  label.htmlFor = entry.id;
  notice.setAttribute("role", "alert");
  paste.id = "paste_page";
  read.id = "read_span";
  apply.id = "set_page";
  read.hidden = true;
  for (const b of [paste, cancel, apply, read]) b.type = "button";
  const strip = node("div", "tools");
  strip.append(cancel, apply);
  dialog.append(label, entry, notice, strip);
  document.body.append(dialog);
  $("fileButton").before(paste);
  $("send").before(read);
  paste.onclick = () => {
    notice.textContent = "";
    label.textContent = lang("Paste or type a passage", "粘贴或输入一段文字");
    entry.placeholder = lang("Write your question in the conversation.", "请在对话框中另外输入问题。");
    cancel.textContent = lang("Cancel", "取消");
    apply.textContent = lang("Use as source", "用作原文");
    dialog.showModal();
    entry.focus();
  };
  dialog.addEventListener("cancel", e => { if (ui.busy) e.preventDefault(); });
  cancel.onclick = () => { if (!ui.busy) { dialog.close(); entry.value = ""; } };
  apply.onclick = () => run(async () => {
    if (!entry.value.trim()) {
      notice.textContent = lang("Enter a passage first.", "请先输入原文。");
      entry.focus();
      return;
    }
    cancel.disabled = apply.disabled = true;
    try {
      await put({ kind: "text", value: entry.value });
      dialog.close();
      entry.value = "";
      $("query").focus();
    } catch (error) {
      notice.textContent = error.message;
    } finally {
      cancel.disabled = apply.disabled = false;
    }
  });
  dialog.addEventListener("close", () => { entry.value = ""; });
  read.onclick = () => run(() => submit(true));
}
