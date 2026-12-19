"use strict";
const $ = (id) => document.getElementById(id);
const fields = { question: [], source: [] },
  inputNodes = {};
let busy = false,
  latest = null,
  edits = [],
  changing = null;
const names = {
  question: "Prompt",
  source: "Second field",
  history: "Retained ink",
  answer: "Reply",
};
const markTypes = {
  text: "Text",
  image: "Page image",
  mark: "One glyph",
  tokens: "Token IDs",
  frames: "Framed PNGs",
  walsh: "Walsh packet",
};
const imgTypes = "image/png,image/jpeg,image/webp";
function make(tag, text, cls) {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
function showNote(msg, bad = false) {
  $("message").hidden = !msg;
  $("message").textContent = msg;
  $("message").classList.toggle("bad", bad);
}
function error(e) {
  const msg = e.message || String(e);
  if ($("edit").open) $("editMessage").textContent = msg;
  else {
    showNote(msg, true);
    $("message").scrollIntoView({ block: "nearest" });
  }
}
function button(label, run, cls = "quiet", title = "") {
  const b = make("button", label, cls);
  b.type = "button";
  if (title) {
    b.title = title;
    b.setAttribute("aria-label", title);
  }
  b.onclick = run;
  return b;
}
async function post(body) {
  const text = JSON.stringify(body);
  if (new Blob([text]).size > 34 * 2 ** 20)
    throw Error("The request exceeds 34 MiB. Choose a smaller image.");
  const res = await fetch("/page", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: text,
  });
  const json = await res.json();
  if (!res.ok)
    throw Error(
      json.error || "The local writer could not process this request.",
    );
  return json;
}
function block(v) {
  busy = v;
  document.querySelector(".cols").inert = v;
  $("edit").inert = v;
  $("write").disabled = v;
  $("continue").disabled = v;
}
function forget() {
  latest = null;
  edits = [];
  replay = null;
  historySheet = null;
  historyImage = null;
  inkAgain = null;
  URLs.clear();
  $("inview").hidden = true;
  $("result").hidden = true;
  $("empty").hidden = false;
  $("stop").textContent = "";
  for (const k of [
    "downloads",
    "inputs",
    "replyMarks",
    "kept",
    "actions",
    "transcript",
  ])
    $(k).replaceChildren();
  showNote("");
}
function choose(accept, multi, done) {
  const f = make("input");
  f.type = "file";
  f.accept = accept;
  f.multiple = multi;
  f.onchange = async () => {
    if (!f.files.length || busy) return;
    block(true);
    try {
      const batch = Array.from(f.files).sort((a, b) =>
        a.name.localeCompare(b.name, undefined, { numeric: true }),
      );
      if (
        batch.length > 64 ||
        batch.reduce((n, x) => n + x.size, 0) > 24 * 2 ** 20
      )
        throw Error("Use at most 64 files and 24 MiB.");
      let data = [];
      for (const file of batch)
        data.push(
          await new Promise((yes, no) => {
            const r = new FileReader();
            r.onload = () => yes(r.result.split(",")[1]);
            r.onerror = () => no(Error("File could not be read"));
            r.readAsDataURL(file);
          }),
        );
      block(false);
      await done(data, batch[0].name);
    } catch (e) {
      error(e);
    } finally {
      block(false);
    }
  };
  f.click();
}
function createField(k) {
  const bar = make("div", null, "toolbar");
  const add = (type, val = "", title = "") => {
    if (fields[k].length >= 32)
      return error(Error("Use at most 32 parts in each field."));
    forget();
    const item = { type, val, title };
    const last = fields[k].at(-1);
    if (last?.type === "text" && !last.val && type !== "text")
      fields[k].splice(-1, 0, item);
    else fields[k].push(item);
    draw(k);
    if (type === "text" || type === "tokens")
      $(k)
        .querySelectorAll("textarea")
        [
          fields[k].filter((x) => ["text", "tokens"].includes(x.type)).length -
            1
        ].focus();
  };
  const attach = (type) =>
    choose(
      type === "frames" ? "image/png" : type === "walsh" ? ".walsh" : imgTypes,
      type === "frames",
      (data, title) => add(type, type === "frames" ? data : data[0], title),
    );
  bar.append(
    button("＋ Page", () => attach("image"), "minor", "Add a page image"),
    button("＋ One glyph", () => attach("mark"), "minor", "Add one glyph"),
    button("＋ Text", () => add("text"), "minor"),
  );
  const sel = make("select");
  sel.setAttribute("aria-label", "Add a saved stream to " + names[k]);
  for (const type of ["", "frames", "tokens", "walsh"]) {
    const o = make("option", markTypes[type] || "Import…");
    o.value = type;
    sel.append(o);
  }
  sel.onchange = () => {
    const t = sel.value;
    sel.value = "";
    if (t === "tokens") add(t);
    else if (t) attach(t);
  };
  bar.append(sel);
  inputNodes[k] = make("div");
  $(k).append(bar, inputNodes[k]);
}
function draw(k) {
  const parts = fields[k];
  inputNodes[k].replaceChildren();
  parts.forEach((item, i) => {
    const box = make("div", null, "segment"),
      top = make("div", null, "line");
    const title = names[k] + " part " + (i + 1);
    top.append(
      make(
        "small",
        String(i + 1).padStart(2, "0") +
          "   /   " +
          markTypes[item.type] +
          (item.title ? " · " + item.title : ""),
      ),
    );
    const shift = (d) => {
      forget();
      parts.splice(i, 1);
      parts.splice(i + d, 0, item);
      draw(k);
    };
    if (i)
      top.append(
        button("↑", () => shift(-1), "quiet", "Move " + title + " up"),
      );
    if (i + 1 < parts.length)
      top.append(
        button("↓", () => shift(1), "quiet", "Move " + title + " down"),
      );
    top.append(
      button(
        "Remove",
        () => {
          forget();
          parts.splice(i, 1);
          draw(k);
        },
        "quiet",
        "Remove " + title,
      ),
    );
    box.append(top);
    if (["text", "tokens"].includes(item.type)) {
      const t = make("textarea");
      t.value = item.val;
      t.spellcheck = false;
      t.dir = "auto";
      t.setAttribute("aria-label", title + " " + markTypes[item.type]);
      t.placeholder =
        item.type === "tokens"
          ? "Enter an array of native token IDs"
          : k === "source"
            ? "Add the second field…"
            : "Type a passage and a question, or a translation request…";
      t.oninput = () => {
        item.val = t.value;
        forget();
      };
      t.onkeydown = (e) => {
        if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !e.isComposing) {
          e.preventDefault();
          submit("ink.write");
        }
      };
      box.append(t);
    } else if (["image", "mark"].includes(item.type)) {
      const img = make("img");
      img.alt = title;
      img.src = "data:image/png;base64," + item.val;
      box.append(img);
    } else
      box.append(
        make(
          "p",
          item.type === "frames"
            ? item.val.length + " frame(s) in file order"
            : "Binary symbol stream",
        ),
      );
    inputNodes[k].append(box);
  });
}
function pack(k) {
  return fields[k]
    .filter((t) => t.val !== "")
    .map((t) => {
      let v = t.val;
      if (t.type === "tokens") {
        try {
          v = JSON.parse(v);
        } catch {
          throw Error("Enter native token IDs as a JSON array.");
        }
        if (
          !Array.isArray(v) ||
          !v.length ||
          !v.every((x) => Number.isSafeInteger(x) && x >= 0)
        )
          throw Error("Each token ID must be a nonnegative integer.");
      }
      return { [t.type]: v };
    });
}
function reset() {
  forget();
  fields.question = [{ type: "text", val: "" }];
  fields.source = [{ type: "text", val: "" }];
  draw("question");
  draw("source");
  $("other").open = false;
  $("maximum").value = 48;
  $("spell").checked = true;
}
const URLs = {
  items: [],
  clear() {
    this.items.forEach((s) => URL.revokeObjectURL(s));
    this.items = [];
  },
};
function link(label, file, str = null) {
  const data =
    str === null
      ? Uint8Array.from(atob(latest.files[file].data), (c) => c.charCodeAt(0))
      : str;
  const a = make("a", label);
  a.href = URL.createObjectURL(
    new Blob([data], { type: "application/octet-stream" }),
  );
  URLs.items.push(a.href);
  a.download = file;
  $("downloads").append(a);
}
function frames(sheet) {
  return sheet.frames.map((n) => latest.files[n].data);
}
function eventWidth(e) {
  return e === "stamp" ? 1 : typeof e === "number" ? e : 0;
}
async function loadSheet(report, meta) {
  if (!meta?.count) return null;
  const img = make("img");
  img.src = "data:image/png;base64," + report.files[meta.preview].data;
  await img.decode();
  if (
    img.width !== 32 * Math.min(16, meta.count) ||
    img.height !== 32 * Math.ceil(meta.count / 16)
  )
    throw Error("The preview does not match the marks.");
  return img;
}
function cells(root, field, sheet, image, count = sheet.count) {
  if (!count) return;
  const box = make("div", null, "marks");
  const nodes = document.createDocumentFragment();
  for (let j = 0; j < count; j++) {
    const t = make("canvas");
    t.width = 32;
    t.height = 32;
    t.getContext("2d").drawImage(
      image,
      32 * (j % 16),
      32 * Math.floor(j / 16),
      32,
      32,
      0,
      0,
      32,
      32,
    );
    const title = names[field] + " " + (j + 1);
    const c = button(
      "",
      () => (field === "answer" ? select(j, c) : openEdit(field, j, t)),
      "cell",
      title,
    );
    c.id = field + "-mark-" + j;
    c.append(t);
    if (field === "answer") {
      const z = latest.citations[j];
      if (z.field) c.classList.add("lift");
      c.title =
        title +
        " · " +
        (z.field ? names[z.field] + " " + (z.position + 1) : "drawn");
      c.setAttribute("aria-label", c.title);
    }
    if (
      edits.some(
        (e) => field !== "answer" && e.field === field && e.position === j,
      )
    )
      c.classList.add("edited");
    nodes.append(c);
  }
  box.append(nodes);
  root.append(box);
}
function select(j, node) {
  const c = latest.citations[j];
  document
    .querySelectorAll(".selected,.origin")
    .forEach((t) => t.classList.remove("selected", "origin"));
  node.classList.add("selected");
  let desc = "Mark " + (j + 1) + " · decision " + (c.step + 1) + " · ";
  if (c.field) {
    desc +=
      "copied from " + names[c.field].toLowerCase() + " " + (c.position + 1);
    if (c.emitted !== c.observed) desc += " after editing";
    const o = $(c.field + "-mark-" + c.position);
    if (o) {
      o.classList.add("origin");
      const area = o.parentElement;
      area.scrollTop =
        o.getBoundingClientRect().top -
        area.getBoundingClientRect().top +
        area.scrollTop -
        area.clientHeight / 2;
    }
  } else desc += "drawn by the model";
  $("trace").textContent = desc;
}
function openEdit(field, position, canvas) {
  changing = { field, position };
  $("editTitle").textContent = names[field] + " " + (position + 1);
  const g = $("sample").getContext("2d");
  g.imageSmoothingEnabled = false;
  g.drawImage(canvas, 0, 0, 96, 96);
  $("editMessage").textContent = "";
  $("replacement").value = "";
  $("edit").showModal();
  $("replacement").focus();
}
function edit(mark) {
  const { field, position } = changing;
  if (mark.text === "") {
    error(Error("Enter a character or choose a picture."));
    return;
  }
  const changed = edits.filter(
    (e) => e.field !== field || e.position !== position,
  );
  changed.push({ field, position, mark });
  return submit(
    "ink.view",
    field === "history" || !!latest.prefix_events?.length,
    changed,
  );
}
let replay = null,
  historyImage = null,
  historySheet = null,
  inkAgain = null;
function showPrefix() {
  const n = +$("through").value;
  $("howMany").textContent =
    n +
    " / " +
    replay.events.length +
    (replay.events.length === 1 ? " decision" : " decisions");
  const width = replay.events
    .slice(0, n)
    .reduce((s, e) => s + eventWidth(e), 0);
  $("kept").replaceChildren();
  if (width) cells($("kept"), "history", historySheet, historyImage, width);
  else $("kept").append(make("p", "No visible marks in this prefix."));
}
function present(report, views, changes, history) {
  URLs.clear();
  latest = report;
  edits = changes.filter((c) => c.field !== "history" || report.read_only);
  $("inputs").replaceChildren();
  for (const k of ["question", "source"]) {
    const s = report[k]?.working;
    if (!s) continue;
    const t = make("div", null, "fieldTitle");
    t.append(make("span", names[k]), make("span", s.count + " marks"));
    $("inputs").append(t);
    cells($("inputs"), k, s, views[k]);
  }
  $("inview").hidden = false;
  $("edits").textContent = edits.length
    ? edits.length + " changed"
    : "Original inputs";
  $("undo").hidden = !edits.length;
  $("replyMarks").replaceChildren();
  $("downloads").replaceChildren();
  $("actions").replaceChildren();
  $("events").open = false;
  $("stop").classList.toggle(
    "warn",
    report.stop === "limit" || !!report.lookup,
  );
  const completed = !report.read_only;
  $("stop").textContent = completed
    ? report.stop === "limit"
      ? "Limit reached"
      : report.stop === "eos"
        ? "Finished"
        : report.stop
    : "";
  const prefix = completed
    ? report.resume
    : history
      ? { ...report.feedback, events: report.prefix_events }
      : null;
  replay = completed
    ? prefix
      ? { frames: frames(prefix), events: prefix.events }
      : null
    : history;
  historySheet = prefix;
  historyImage = views.prefix;
  $("branch").hidden = !replay?.events?.length;
  $("again").disabled = !report.answer?.count;
  $("empty").hidden = completed || !!history;
  $("result").hidden = !completed && !history;
  $("stats").textContent = completed
    ? report.answer.count +
      (report.answer.count === 1 ? " new mark · " : " new marks · ") +
      report.actions.length +
      (report.actions.length === 1 ? " decision · " : " decisions · ") +
      (1000 * report.write_seconds).toFixed(0) +
      " ms writing" +
      (report.lookup ? " · lookup requested, no search run" : "")
    : "Inspect the retained marks, then continue.";
  $("events").hidden = !completed;
  document.querySelector(".legend").hidden = !report.answer?.count;
  $("trace").hidden = !report.answer?.count;
  $("trace").textContent = "Select a mark to see its origin.";
  $("reading").hidden = !report.spelling;
  $("transcript").textContent = "";
  if (completed) {
    inkAgain = frames(report.answer);
    if (report.answer.count) {
      cells($("replyMarks"), "answer", report.answer, views.answer);
      link("Ink sheet", report.answer.ink);
      report.answer.frames.forEach((f, i) =>
        link(
          report.answer.frames.length === 1 ? "Framed PNG" : "Frame " + (i + 1),
          f,
        ),
      );
    } else
      $("replyMarks").append(
        make("p", "The writer returned no visible marks."),
      );
    if (report.spelling) {
      const s = report.spelling;
      $("transcript").textContent =
        s.text ?? s.letters.map((t) => t ?? "□").join("");
      const missing = s.letters.filter((t) => t === null).length;
      const predicted = s.letters.filter(
        (t, i) => t !== null && s.known[i] === null,
      ).length;
      $("readingNote").textContent = [
        missing ? missing + " unresolved (□)" : "",
        predicted ? predicted + " inferred from appearance" : "",
        "Spelling can be wrong.",
      ]
        .filter(Boolean)
        .join(" · ");
      if (s.tokens) link("Token IDs", "answer.json", JSON.stringify(s.tokens));
      if (s.field) link("Walsh packet", s.field);
    }
    const actions = report.boundaries.events;
    report.actions.forEach((a, i) => {
      const event = actions[i];
      const label =
        typeof event === "number" ? "copy " + event : (event ?? report.stop);
      $("actions").append(make("li", label + " · log p " + a.logp.toFixed(3)));
    });
    const { files, ...meta } = report;
    link("Trace", "trace.json", JSON.stringify(meta, null, 2));
  }
  if (replay) {
    $("through").max = replay.events.length;
    $("through").value = replay.events.length;
    showPrefix();
  }
  if ($("edit").open) $("edit").close();
}
async function submit(op, useHistory = false, changes = edits) {
  if (busy) return;
  block(true);
  try {
    const question = pack("question"),
      source = pack("source");
    if (!question.length) throw Error("Add a question, text or a page first.");
    if (!$("maximum").value || !$("maximum").validity.valid)
      throw Error("Choose from 1 to 256 decisions.");
    let history = null;
    if (useHistory && replay && latest) {
      const through = +$("through").value;
      if (through) history = { ...replay, through };
    }
    const width = history
      ? history.events
          .slice(0, history.through)
          .reduce((s, e) => s + eventWidth(e), 0)
      : 0;
    changes = changes.filter(
      (e) => e.field !== "history" || e.position < width,
    );
    showNote(op === "ink.view" ? "Reading the input…" : "Writing locally…");
    const report = await post({
      op,
      question,
      source: source.length ? source : null,
      maximum: +$("maximum").value,
      spelling: $("spell").checked,
      history,
      edits: changes,
    });
    const views = {};
    for (const k of ["question", "source"])
      views[k] = await loadSheet(report, report[k]?.working);
    views.prefix = await loadSheet(report, report.resume ?? report.feedback);
    views.answer = await loadSheet(report, report.answer);
    present(report, views, changes, history);
    showNote("");
    if (matchMedia("(max-width:850px)").matches)
      (op === "ink.write" ? $("reply") : $("inview")).scrollIntoView({
        block: "start",
      });
  } catch (e) {
    showNote("");
    error(e);
  } finally {
    block(false);
  }
}
for (const k of ["question", "source"]) createField(k);
$("clear").onclick = reset;
$("guide").onclick = () => $("help").showModal();
document
  .querySelectorAll("dialog .close")
  .forEach((b) => (b.onclick = () => b.closest("dialog").close()));
$("preview").onclick = () => submit("ink.view");
$("write").onclick = () => submit("ink.write");
$("undo").onclick = () => submit("ink.view", true, edits.slice(0, -1));
$("change").onclick = () => edit({ text: $("replacement").value });
$("replacement").onkeydown = (e) => {
  if (e.key === "Enter" && !e.isComposing) $("change").click();
};
$("upload").onclick = () =>
  choose(imgTypes, false, (data) => edit({ mark: data[0] }));
$("through").oninput = showPrefix;
$("continue").onclick = () => submit("ink.write", true);
$("again").onclick = () => {
  const val = inkAgain;
  reset();
  fields.question.unshift({ type: "frames", val, title: "Previous reply" });
  draw("question");
  $("prompt").scrollIntoView({ block: "nearest" });
};
reset();
post({ op: "ink.info" })
  .then((info) => {
    $("model").textContent =
      (info.entries / 1e6).toFixed(2) + "M parameters · local";
    $("hash").textContent = "Writer SHA-256 " + info.weights;
  })
  .catch(error);
