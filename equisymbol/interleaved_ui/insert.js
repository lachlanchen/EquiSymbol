"use strict";
// The numbered markers belong to the editor. Only the anonymous pictures and
// surrounding runs of text are sent to the model.
{
  const photos = new Map();
  let next = 0;
  const button = make(
    "button",
    $("composer").querySelector(".tools"),
    "insert",
    tr("Insert picture", "插图"),
  );
  button.id = "insert";
  $("addPage").after(button);
  button.title = tr("Put a picture at the cursor", "在光标处插入一张图片");
  const explain = make(
    "p",
    $("guide"),
    "",
    tr(
      "Insert picture places an image at the cursor. Move its numbered tag to reposition it. Its pixels enter the model at that location. The tag stays in the editor. Save question keeps the original picture in the glyph stream.",
      "插图会把图片放在光标处。移动编号可调整图片位置。模型在相应位置读入图像，编号仅供编辑。保存问题时，字形流会保留图片原件。",
    ),
  );
  explain.id = "mixedHelp";
  const upload = make("input", $("composer"));
  upload.type = "file";
  upload.accept = "image/png,image/jpeg,image/webp";
  upload.hidden = true;
  upload.id = "inlineFile";
  const previewBar = make("div", $("composer"), "insertions");
  promptBox.after(previewBar);
  function inUse() {
    return (
      question === null &&
      Array.from(photos.keys()).some((k) => promptBox.value.includes(k))
    );
  }
  function orderedPictures() {
    const ordered = new Map();
    for (const { 0: k } of promptBox.value.matchAll(/〔[0-9]+〕/g)) {
      if (photos.has(k)) ordered.set(k, photos.get(k));
    }
    return ordered;
  }
  function pictures() {
    previewBar.replaceChildren();
    if (question !== null) return;
    const order = orderedPictures();
    for (const [k, data] of order) {
      const cel = make("div", previewBar, "miniature");
      const pic = make("img", cel);
      pic.src = "data:" + data.mime + ";base64," + (data.preview || data.value);
      pic.alt = k;
      make("span", cel, "", k);
      const drop = make("button", cel, "", "×");
      drop.type = "button";
      drop.disabled = busy;
      drop.setAttribute("aria-label", tr("Remove ", "删除 ") + k);
      drop.onclick = () => {
        if (busy) return;
        promptBox.value = promptBox.value.replaceAll(k, "");
        photos.delete(k);
        pictures();
        promptBox.focus();
      };
    }
    if (order.size === 2) {
      const switcher = make(
        "button",
        previewBar,
        "swapPictures",
        order.values().next().value.preview || [...order.values()][1].preview
          ? tr("Swap inserts", "交换位置")
          : tr("Swap pictures", "交换图片"),
      );
      switcher.id = "reversePictures";
      switcher.type = "button";
      switcher.disabled = busy;
      switcher.onclick = () => {
        if (busy) return;
        const [a, b] = order.keys();
        promptBox.value = promptBox.value.replace(/〔[0-9]+〕/g, (k) =>
          k === a ? b : k === b ? a : k,
        );
        pictures();
        promptBox.focus();
      };
    }
  }
  function add(value, mime, preview = null) {
    for (const k of photos.keys())
      if (!promptBox.value.includes(k)) photos.delete(k);
    if (photos.size >= 8)
      throw Error(tr("Use up to eight pictures.", "最多插入八张图片。"));
    let token;
    do token = "〔" + ++next + "〕";
    while (promptBox.value.includes(token));
    photos.set(token, { value, mime, preview });
    promptBox.setRangeText(
      token,
      promptBox.selectionStart,
      promptBox.selectionEnd,
      "end",
    );
    pictures();
  }
  connectStrips(add);
  function values() {
    const result = [];
    let at = 0,
      used = 0;
    for (const m of promptBox.value.matchAll(/〔[0-9]+〕/g)) {
      const data = photos.get(m[0]);
      if (!data) continue;
      if (m.index > at)
        result.push({
          kind: "text",
          value: promptBox.value.slice(at, m.index),
        });
      result.push({
        kind: data.preview ? "glyphs" : "image",
        value: data.value,
      });
      used++;
      at = m.index + m[0].length;
    }
    if (used > 8)
      throw Error(tr("Use up to eight pictures.", "最多插入八张图片。"));
    if (at < promptBox.value.length)
      result.push({ kind: "text", value: promptBox.value.slice(at) });
    return { kind: "sequence", value: result };
  }
  async function loadInline(file) {
    if (!file || busy) return;
    loading(true);
    try {
      if (
        file.size > 32 << 20 ||
        !["image/png", "image/jpeg", "image/webp"].includes(file.type)
      )
        throw Error(
          tr(
            "Choose a PNG, JPEG or WebP up to 32 MiB.",
            "请使用不超过 32 MiB 的 PNG、JPEG 或 WebP。",
          ),
        );
      add(await asData(file), file.type);
    } catch (e) {
      fail(e);
    } finally {
      loading(false);
      promptBox.focus();
    }
  }
  button.onclick = () => {
    if (question)
      return fail(
        Error(
          tr(
            "Choose Type instead to insert an image into text.",
            "点击“改用文字”后再插图。",
          ),
        ),
      );
    upload.value = "";
    upload.click();
  };
  upload.onchange = () => loadInline(upload.files[0]);
  promptBox.addEventListener("input", pictures);
  function resetPictures() {
    photos.clear();
    previewBar.replaceChildren();
    next = 0;
  }
  $("reset").addEventListener("click", resetPictures);
  for (const key of ["translation", "origin"])
    $(key).addEventListener("click", resetPictures);
  const sample = make(
    "button",
    $("examples"),
    "two",
    tr("Compare two notes", "对照两张便条"),
  );
  sample.id = "twoNotes";
  sample.onclick = async () => {
    if (busy) return;
    loading(true);
    try {
      const data = await Promise.all(
        [0, 1].map(async (n) => {
          const r = await fetch("/examples/train-page-" + n + ".png");
          if (!r.ok) throw Error("Missing note");
          return asData(await r.blob());
        }),
      );
      question = source = note = null;
      $("follow").checked = false;
      resetPictures();
      promptBox.value = tr("In the first note ", "第一张便条");
      add(data[0], "image/png");
      promptBox.value += tr(" and the second ", "和第二张便条");
      add(data[1], "image/png");
      promptBox.value += tr(
        ", where did Li Ming go on Saturday morning? Give the two city names in order.",
        "中，李明周六早上分别去了哪里？按顺序写出两个城市的名字。",
      );
      pictures();
    } catch (e) {
      fail(e);
    } finally {
      loading(false);
      promptBox.focus();
    }
  };

  // Inline submissions use the same conversation, raw mark events, follow-up
  // state and download controls as ordinary questions.
  async function submit() {
    if (busy || !state.tab) return;
    let value;
    try {
      value = values();
    } catch (e) {
      fail(e);
      return;
    }
    const follow = $("follow").checked && state.follow;
    loading(true);
    $("intro").hidden = $("examples").hidden = true;
    const t = newTurn(promptBox.value);
    const images = make("div", t.turn, "sentPictures");
    t.response.before(images);
    for (const [key, data] of orderedPictures()) {
      const frame = make("figure", images);
      const img = make("img", frame);
      img.src = "data:" + data.mime + ";base64," + (data.preview || data.value);
      img.alt = key;
      make("figcaption", frame, "", key);
    }
    t.turn.scrollIntoView({ block: "start" });
    try {
      const result = await call(
        "ask",
        {
          question: value,
          page: source,
          follow,
          sight: $("sight").checked,
          limit: Number($("limit").value),
        },
        (e) => listen(t, e),
      );
      const view = result.answer.view;
      if (view.route === "inline") {
        t.route = tr("Writing + pictures", "文字与插图");
        make(
          "p",
          t.info,
          "stats",
          view.pictures.join(" + ") + tr(" visual positions", " 个图像位置"),
        );
      } else if (view.fallback) {
        make(
          "p",
          t.info,
          "stats",
          tr("The reader kept the complete picture.", "模型按整幅图片读取。"),
        );
      }
      finish(t, result);
      state = result;
      $("follow").checked = result.follow;
      source = note = question = null;
      promptBox.value = "";
      resetPictures();
    } catch (e) {
      t.status.textContent = tr("Could not finish this turn", "本轮没有完成");
      t.status.className = "fault";
      fail(e);
    } finally {
      loading(false);
      promptBox.focus({ preventScroll: true });
      t.turn.scrollIntoView({ block: "start" });
    }
  }
  function intercept(e) {
    if (!inUse()) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    submit();
  }
  $("send").addEventListener("click", intercept, true);
  promptBox.addEventListener(
    "keydown",
    (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) intercept(e);
    },
    true,
  );
  if ($("books"))
    $("books").addEventListener(
      "click",
      (e) => {
        if (!inUse()) return;
        e.preventDefault();
        e.stopImmediatePropagation();
        fail(
          Error(
            tr(
              "Send this illustrated question directly, or remove the pictures to look up a book.",
              "含插图的问题请点发送。查书请先移除插图。",
            ),
          ),
        );
      },
      true,
    );
  // Loading a saved question temporarily hides the editable inline draft.
  new MutationObserver(() => {
    pictures();
  }).observe(promptBox, { attributes: true, attributeFilter: ["hidden"] });
}
