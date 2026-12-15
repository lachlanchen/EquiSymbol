// This file is inserted inside the offline reader closure.
let panel = null;
const starts = new URLSearchParams(location.search);
function current() {
  return el("version").value;
}
function versionName(name) {
  return el("version").querySelector('option[value="' + name + '"]').textContent;
}
function explain() {
  const repeated = {
    original: t(
      "初始阅读器，学过英文和简体中文问答。",
      "The original reader learned from English and simplified Chinese questions.",
    ),
    more: t(
      "在原有训练上加入了 20,538 道繁体中文阅读题。",
      "Continued training with 20,538 additional traditional Chinese questions.",
    ),
    together: t(
      "学习相同题目，另加约束，鼓励字体和字形变化时选中相同位置。",
      "The same extra questions, with an incentive to choose the same location across two prints.",
    ),
  };
  const hidden = el("hideQ").checked;
  el("versionNote").dataset.hidden = String(hidden);
  el("versionNote").textContent = hidden
    ? t(
        "问题已遮住。模型只看到问题的长度和位置。取消勾选可恢复原问题。",
        "Question hidden. Only its length and positions remain. Uncheck to restore the question.",
      )
    : repeated[current()] +
      t(
        " 三个实验版本各有 381,666 个参数，系统字体会影响答案。",
        " Each experimental reader has 381,666 parameters. Device fonts may change the answer.",
      );
}
function selectVersion() {
  if (!panel) return;
  const choice = panel[current()];
  engine = choice.engine;
  Object.assign(info, { data_sha256: choice.data_sha256, format: choice.format, weights: choice.weights });
  explain();
}
function clearComparison() {
  const box = el("readings");
  box.replaceChildren();
  box.hidden = true;
  el("compareNote").hidden = true;
}
function moreAnswers() {
  clearComparison();
  explain();
  if (!result.others) return;
  const box = el("readings");
  box.hidden = false;
  for (const name of PocketPanel.names) {
    const { start, length } = result.others[name];
    const line = document.createElement("article"),
      button = document.createElement("button"),
      inkrow = document.createElement("div"),
      n = document.createElement("small");
    line.className = "reading";
    line.dataset.model = name;
    const use = name === current();
    line.setAttribute("aria-pressed", String(use));
    button.type = "button";
    button.textContent = versionName(name) + (use ? t(" · 当前", " · Selected") : "");
    button.onclick = () => {
      el("version").value = name;
      changeModel();
      el("version").focus();
    };
    inkrow.className = "inkrow";
    for (const c of state.p.cells.slice(start, start + length)) {
      const cv = PocketInput.canvas(c);
      cv.style.height = "42px";
      cv.style.width = (42 * c.width) / c.height + "px";
      inkrow.append(cv);
    }
    n.textContent =
      t("第 ", "Cells ") + (start + 1) + (length === 1 ? "" : "–" + (start + length)) + t(" 格", "");
    line.append(button, inkrow, n);
    box.append(line);
  }
  const distinct = new Set(Object.values(result.others).map((v) => v.start + "/" + v.length)).size;
  const note = el("compareNote");
  note.hidden = false;
  note.textContent = t(
    "选出了 " + distinct + " 个不同区间。点击版本名可查看原图与位置编码。主结果的耗时只含所选模型。",
    "Distinct selections " +
      distinct +
      " of 3. Select a reader name for its original ink and address. Timing covers the selected reader only.",
  );
}
function changeModel() {
  if (!ready) return;
  selectVersion();
  localize();
  if (state || (el("q").value && el("p").value)) read();
}
function compareAnswers(obs, main) {
  if (!el("compare").checked) return null;
  const all = {};
  for (const name of PocketPanel.names)
    all[name] = current() === name ? main : panel[name].engine.score(obs);
  return all;
}
function setChoices() {
  const chosen = starts.get("version");
  el("version").value = PocketPanel.names.includes(chosen) ? chosen : "more";
  el("compare").checked = starts.get("compare") === "1";
  el("hideQ").checked = starts.get("hide") === "1";
  for (const id of ["version", "compare", "hideQ"]) {
    el(id).disabled = false;
    el(id).onchange = changeModel;
  }
  selectVersion();
}
