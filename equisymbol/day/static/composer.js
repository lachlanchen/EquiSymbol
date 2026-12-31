// A question is assembled and verified separately from the next inference.
const composer = (() => {
  Object.assign(words, {
    compose: ["Insert into question", "插入新问题"],
    joinTitle: ["Build a question around these marks", "围绕这段字形提问"],
    joinTip: [
      "Add words on either side. Include any spaces you need. You can change the page after setting the question.",
      "在字形前后输入文字，保留所需空格。设好问题后仍可更换页面。",
    ],
    joinFile: ["Add words around this strip", "在字形前后添加文字"],
    beforeInk: ["Before the strip", "字形之前"],
    afterInk: ["After the strip", "字形之后"],
    fixedInk: ["Original strip", "原字形"],
    joinPreview: ["Question as glyphs", "完整问题的字形"],
    saveJoin: ["Save EQG", "保存 EQG"],
    cancelJoin: ["Cancel", "取消"],
    useJoin: ["Set question", "设为问题"],
    chatJoin: ["Draft in new chat", "在新对话中起草"],
    joined: ["New question", "新问题"],
    notValid: [
      "The question needs a readable EQG file and up to 256 marks in all.",
      "请提供能读取的 EQG 文件。问题最多可包含 256 个字形。",
    ],
    cannotJoin: [
      "The question could not be checked. Try again.",
      "暂时无法核对问题，请重试。",
    ],
  });
  const chatLink = el("ask-join");
  chatLink.hidden = !companion;
  const pane = el("composer"),
    first = el("before-ink"),
    last = el("after-ink"),
    use = el("apply-join"),
    save = el("save-join"),
    error = el("join-error"),
    place = make("button"),
    fileButton = make("button", "", "sample");
  place.id = "compose";
  fileButton.id = "join-file";
  el("usequestion").after(place);
  el("askbox").after(fileButton);
  let current = null,
    ready = null,
    ticket = 0,
    timer,
    href = null,
    pending = null;
  function invalidate() {
    ++ticket;
    clearTimeout(timer);
    chatLink.disabled = use.disabled = true;
    save.hidden = true;
    if (href) URL.revokeObjectURL(href);
    href = null;
    save.removeAttribute("href");
    ready = null;
    el("joined-ink").replaceChildren();
    error.textContent = "";
    error.hidden = true;
  }
  function clear() {
    if (pane.open) pane.close();
    invalidate();
    current = null;
    first.value = last.value = "";
    el("join-source").replaceChildren();
    el("joint-count").textContent = el("mark-count").textContent = "";
  }
  function image(key, data, alt) {
    const node = make("img");
    node.alt = alt;
    node.src = imageURL(data);
    el(key).replaceChildren(node);
  }
  const length = (s) => Array.from(s).length;
  const tell = (reason) => {
    error.textContent = t(reason);
    error.hidden = false;
  };
  async function makePreview(id) {
    if (pending) await pending;
    if (id !== ticket || !current || !pane.open) return;
    const request = {
      mode: "insert",
      before: first.value,
      after: last.value,
      strip: current.field,
    };
    const run = async () => {
      try {
        const res = await requestJSON("/answer", request);
        const raw = await res.text();
        if (id !== ticket) return;
        if (!res.ok) throw Error("cannotJoin");
        const msg = JSON.parse(raw);
        if (msg.error) throw Error("notValid");
        const item = msg.result,
          q = item.strip,
          centre = item.centre;
        const hash = hex(
          await crypto.subtle.digest("SHA-256", bytes(request.strip.data)),
        );
        if (
          item.from_packet !== hash ||
          item.start !== length(request.before) ||
          item.stop <= item.start ||
          item.stop + length(request.after) !== q.marks ||
          q.marks > 256 ||
          centre.marks !== item.stop - item.start ||
          (current.n && current.n !== item.stop - item.start)
        )
          throw Error("digest");
        await verifyInk(item.blobs, { question: q, centre });
        if (id !== ticket || !pane.open) return;
        current.n = centre.marks;
        image("join-source", item.blobs[centre.png], t("fixedInk"));
        const thumb = item.blobs[q.png];
        el("mark-count").textContent = t("fixedInk") + " · " + current.n;
        el("joint-count").textContent = q.marks + " / 256";
        image("joined-ink", thumb, t("joinPreview"));
        ready = {
          name: t("joined") + " · EQG",
          field: fieldBlob(item.blobs[q.packet]),
          thumb,
        };
        href = URL.createObjectURL(
          new Blob([bytes(ready.field.data)], {
            type: "application/octet-stream",
          }),
        );
        save.href = href;
        save.hidden = false;
        chatLink.disabled = use.disabled = false;
      } catch (err) {
        if (id === ticket)
          tell(err.message === "notValid" ? "notValid" : "cannotJoin");
      }
    };
    pending = run();
    await pending;
  }
  function refresh(now = false) {
    invalidate();
    const len = length(first.value) + length(last.value) + (current.n || 0);
    el("joint-count").textContent = current.n ? len + " / 256" : "…";
    if (len > 256) return tell("notValid");
    const id = ticket;
    timer = setTimeout(() => makePreview(id), now ? 0 : 150);
  }
  function open(item, n) {
    if (flight || !item) return;
    clear();
    current = { field: item.field, n, thumb: item.thumb };
    el("mark-count").textContent = t("fixedInk") + (n ? " · " + n : "");
    if (item.thumb) image("join-source", item.thumb, t("fixedInk"));
    pane.showModal();
    first.focus();
    refresh(true);
  }
  chatLink.onclick = () => {
    if (!companion || !ready || flight || active || changing || !pane.open)
      return;
    const q = ready;
    clear();
    win.close();
    fresh();
    session.mode = "ask";
    accept(q, true);
  };
  use.onclick = () => {
    if (!ready || flight || !pane.open) return;
    const q = ready;
    clear();
    leaveBooks();
    resetPrior();
    questionBox.set(q);
    questionBox.focus();
    el("askbox").scrollIntoView({ block: "nearest" });
  };
  pane.oncancel = (evt) => {
    evt.preventDefault();
    clear();
  };
  pane.onkeydown = (evt) => {
    evt.stopPropagation();
    if (evt.key === "Enter" && !evt.isComposing && !use.disabled) {
      evt.preventDefault();
      use.click();
    }
  };
  first.oninput = last.oninput = () => refresh();
  el("join-cancel").onclick = clear;
  fileButton.onclick = () => open(questionBox.src(), null);
  place.onclick = () => {
    if (answer?.strips.answer) open(reuse(), answer.strips.answer.marks);
  };
  function sync(enabled, running) {
    place.textContent = t("compose");
    fileButton.textContent = t("joinFile");
    place.hidden = !answer?.strips.answer;
    place.disabled = !enabled || running || answer?.strips.answer?.marks > 256;
    fileButton.disabled = !enabled || running;
    const field = questionBox.src()?.field;
    fileButton.hidden = !(
      field?.kind === "pixels" &&
      field.data.length >= 12 &&
      atob(field.data.slice(0, 12)).startsWith("eqglyph\x01")
    );
  }
  return { clear, sync };
})();
