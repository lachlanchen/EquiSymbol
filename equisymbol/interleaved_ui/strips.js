// Reuse a continuous piece of the newest visual turn. A preview is never an input.
function connectStrips(add) {
  const captions = {
    answer: tr("Answer", "回答"),
    question: tr("Question", "问题"),
    page: tr("Page", "书页"),
    decisions: tr("First marks", "回读前的笔画"),
    "page-source": tr("Page · full resolution", "书页 · 原片"),
    "question-source": tr("Question · full resolution", "问题 · 原片"),
    "page-crops": tr("Page · rectified cuts", "书页 · 校正切片"),
    "question-crops": tr("Question · rectified cuts", "问题 · 校正切片"),
    "page-proposed": tr("Page · optical guesses", "书页 · 估读"),
    "question-proposed": tr("Question · optical guesses", "问题 · 估读"),
  };
  const picker = make("dialog", document.body, "pick-ink");
  picker.id = "pickInk";
  picker.setAttribute("aria-labelledby", "pickTitle");
  const bar = make("div", picker, "pick-bar");
  make("strong", bar, "", tr("Pick glyphs", "取字形")).id = "pickTitle";
  const menu = make("select", bar);
  menu.setAttribute("aria-label", tr("Reading stage", "选择阅读阶段"));
  const exit = make("button", bar, "", tr("Close", "关闭"));
  exit.onclick = () => picker.close();
  make(
    "p",
    picker,
    "stats",
    tr(
      "Choose one mark, or the first and last in a run. The original pixels go into your next question.",
      "选一个字形，或点选一段的首尾。原始像素会放入下一条问题中。",
    ),
  );
  const across = make("div", picker, "pick-bar");
  const back = make("button", across, "", tr("Earlier", "上一组"));
  const count = make("span", across);
  const next = make("button", across, "", tr("Later", "下一组"));
  const grid = make("div", picker, "pick-grid");
  const controls = make("div", picker, "pick-bar");
  const selected = make("output", controls);
  selected.setAttribute("aria-live", "polite");
  const action = make(
    "button",
    controls,
    "primary",
    tr("Insert into question", "插入问题"),
  );
  action.id = "reuseInk";
  const error = make("div", picker, "fault");
  error.setAttribute("role", "alert");

  let catalog,
    limit,
    at,
    a,
    b,
    pending = false;
  function range() {
    return {
      field: menu.value,
      start: Math.min(a, b ?? a),
      stop: Math.max(a, b ?? a) + 1,
    };
  }
  function select(position) {
    if (a === undefined || b !== undefined || Math.abs(a - position) >= limit) {
      a = position;
      b = undefined;
    } else b = position;
    refreshRange();
  }
  function refreshRange() {
    const { start, stop } = range();
    const n = catalog[menu.value];
    count.textContent = at + 1 + "–" + Math.min(at + limit, n) + " / " + n;
    selected.textContent =
      a === undefined
        ? tr("Nothing selected", "尚未选择")
        : String(start + 1) + (stop === start + 1 ? "" : "–" + stop);
    const blocked = pending || busy;
    back.disabled = blocked || at === 0;
    next.disabled = blocked || at + limit >= n;
    menu.disabled = blocked;
    action.disabled = blocked || a === undefined;
    [...grid.children].forEach((button, i) => {
      button.disabled = blocked;
      button.setAttribute(
        "aria-pressed",
        String(start <= at + i && at + i < stop),
      );
    });
  }
  async function show(offset) {
    if (pending) return;
    grid.replaceChildren();
    pending = true;
    error.textContent = "";
    at = offset;
    refreshRange();
    try {
      const result = await call("thumbnails", {
        field: menu.value,
        start: at,
        stop: Math.min(at + limit, catalog[menu.value]),
      });
      result.tiles.forEach((frame, i) => {
        const button = make("button", grid);
        image(button, frame, String(at + i + 1));
        button.title = String(at + i + 1);
        button.onclick = () => select(at + i);
      });
    } catch (e) {
      error.textContent = e.message;
    } finally {
      pending = false;
      refreshRange();
    }
  }
  back.onclick = () => show(Math.max(0, at - limit));
  next.onclick = () => show(at + limit);
  menu.onchange = () => {
    a = b = undefined;
    show(0);
  };
  action.onclick = async () => {
    if (busy || pending || a === undefined) return;
    pending = true;
    refreshRange();
    try {
      const { input, preview } = await call("excerpt", range());
      if (!picker.open) return;
      if (question)
        throw Error(
          tr(
            "Switch to typing before inserting glyphs.",
            "请先切换成打字提问。",
          ),
        );
      add(input.value, "image/png", preview);
      picker.close();
      promptBox.focus();
    } catch (e) {
      error.textContent = e.message;
    } finally {
      pending = false;
      refreshRange();
    }
  };
  const previous = finish;
  finish = function (turn, result) {
    previous(turn, result);
    const tools = turn.response.querySelector(":scope > .actions");
    if (!tools) return;
    const choose = make(
      "button",
      tools,
      "choose-ink",
      tr("Pick glyphs", "取字形"),
    );
    choose.onclick = async () => {
      if (busy || pending) return;
      if (question)
        return fail(
          Error(
            tr(
              "Switch to typing before inserting glyphs.",
              "请先切换成打字提问。",
            ),
          ),
        );
      loading(true);
      try {
        const info = await call("thumbnails");
        catalog = info.streams;
        limit = info.limit;
        menu.replaceChildren();
        for (const layer of Object.keys(catalog)) {
          make(
            "option",
            menu,
            "",
            captions[layer] + " · " + catalog[layer],
          ).value = layer;
        }
        a = b = undefined;
        picker.showModal();
      } catch (e) {
        fail(e);
        return;
      } finally {
        loading(false);
      }
      await show(0);
    };
  };
}
