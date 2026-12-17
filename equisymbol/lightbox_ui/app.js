"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const demos = {
    letter: {
      line: "Mia found the notebook in the station cafe. She took it to the lost property office.",
      qs: ["Where did Mia find the notebook?", "What did Mia find?", "Where did she take it?"],
    },
    river: {
      line: "星期三，小陈把明信片寄到了杭州。星期五，小林把画册送到了上海。",
      qs: ["谁把明信片寄到了杭州？", "小陈把明信片寄到了哪里？", "谁把画册送到了上海？"],
    },
    coat: { qs: ["Who wore a coat?", "What color was the coat?"] },
  };
  let state = null,
    mode = "read",
    layer = "working",
    site = null,
    busy = false,
    focused = true,
    current = null;
  let atlas = new Map(),
    seq = 0;
  const url = (data) => "data:image/png;base64," + data;
  const elem = (tag, label = "", name = "") => {
    const e = document.createElement(tag);
    if (label) e.textContent = label;
    if (name) e.className = name;
    return e;
  };
  function button(label, doIt, name = "minimal") {
    const b = elem("button", label, name);
    b.type = "button";
    b.onclick = doIt;
    return b;
  }
  function issue(message) {
    $("error").textContent = message;
    $("error").hidden = !message;
    if (message) $("error").scrollIntoView({ block: "nearest" });
  }
  async function request(task) {
    const response = await fetch("/page", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(task),
    });
    const value = await response.json();
    if (!response.ok) throw Error(value.error || "Unable to read this page");
    return value;
  }
  async function run(message, fn) {
    if (busy) return;
    busy = true;
    issue("");
    $("waiting").hidden = false;
    $("waiting").textContent = message;
    $("surface").inert = true;
    try {
      await fn();
    } catch (e) {
      issue(e.message || String(e));
    } finally {
      busy = false;
      $("surface").inert = false;
      $("waiting").hidden = true;
    }
  }
  function fresh() {
    $("surface").hidden = true;
    $("empty").hidden = false;
    $("discard").disabled = true;
    $("history").replaceChildren();
    $("answer").replaceChildren();
    $("marks").replaceChildren();
    $("source").querySelector("canvas").width = 1;
    $("prompt").value = "";
    $("passage").value = "";
    $("document").value = "";
    $("replacement").value = "";
    $("original").removeAttribute("src");
    $("proposal").removeAttribute("src");
    $("coords").textContent = "";
    $("alternates").replaceChildren();
    if (state?.paper?.close) state.paper.close();
    atlas.clear();
    state = null;
    current = null;
    site = null;
    seq++;
  }
  async function readFile(file) {
    if (!file || file.size > 24 * 1024 * 1024) throw Error("Choose a file up to 24 MiB");
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result.split(",")[1]);
      reader.onerror = () => reject(Error("File could not be read"));
      reader.readAsDataURL(file);
    });
  }
  async function bitmap(data) {
    const img = new Image();
    img.src = url(data);
    await img.decode();
    return img;
  }
  function printPage(text) {
    if (!text.length || text.length > 1600) throw Error("Render 1 to 1,600 signs at once");
    const canvas = elem("canvas");
    canvas.width = 890;
    const ctx = canvas.getContext("2d");
    const font = '28px "Liberation Sans", "Noto Sans CJK SC", sans-serif';
    ctx.font = font;
    const lines = [];
    for (const part of text.split(/\r?\n/)) {
      let line = "";
      for (const segment of part.match(/[a-zA-Z0-9]+|\s+|[^\sa-zA-Z0-9]/gu) || []) {
        if (line && ctx.measureText(line + segment).width > 828) {
          lines.push(line);
          line = "";
        }
        for (const c of segment) {
          if (ctx.measureText(line + c).width > 828) {
            lines.push(line);
            line = "";
          }
          line += c;
        }
      }
      lines.push(line);
    }
    if (lines.length > 64) throw Error("Use a passage of 64 lines or fewer");
    canvas.height = lines.length * 47 + 30;
    ctx.font = font;
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "black";
    lines.forEach((s, i) => ctx.fillText(s, 30, 46 + i * 47));
    return canvas.toDataURL("image/png").split(",")[1];
  }
  function format() {
    const d = $("encoding").value,
      f = $("document");
    const opts = {
      image: [
        "image/png,image/jpeg,image/webp",
        "A single PNG, JPEG or WebP. Use an upright page with legible text.",
      ],
      frames: [
        "image/png",
        "Choose one or more consecutive frames in filename order, including their rulers.",
      ],
      walsh: [".walsh", "Select a packet exported alongside a complete spelling."],
      text: ["", "Read directly from the shapes of your typed letters."],
      tokens: ["", "A JSON array of native vocabulary IDs. This input is decoded to visible marks."],
      print: ["", "The browser typesets your passage. The model sees the resulting PNG."],
    }[d];
    f.value = "";
    f.multiple = d === "frames";
    f.hidden = !opts[0];
    f.required = !f.hidden;
    f.accept = opts[0];
    $("passage").hidden = !f.hidden;
    $("passage").required = f.hidden;
    $("instructions").textContent = opts[1];
  }
  async function input() {
    const d = $("encoding").value,
      s = $("passage").value,
      files = [...$("document").files];
    if (d === "print") return { image: printPage(s) };
    if (d === "tokens") return { tokens: JSON.parse(s) };
    if (d === "text") return { text: s };
    if (files.reduce((n, f) => n + f.size, 0) > 24 * 1024 * 1024)
      throw Error("Use at most 24 MiB of files.");
    if (d === "frames")
      return {
        frames: await Promise.all(
          files
            .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }))
            .map(readFile),
        ),
      };
    return { [d]: await readFile(files[0]) };
  }
  function save(key, b64, kind = "image/png") {
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)),
      blob = new Blob([bytes], { type: kind });
    const link = elem("a"),
      src = URL.createObjectURL(blob);
    link.download = key;
    link.href = src;
    link.click();
    setTimeout(() => URL.revokeObjectURL(src), 30000);
  }
  function downloads(owner, books) {
    const files = books.flatMap((row) => row?.frames || []);
    if (!files.length) return;
    if (files.length === 1) return save(files[0], owner.files[files[0]].data);
    const dialog = elem("dialog"),
      list = elem("div");
    dialog.append(
      elem("h2", "Save numbered frames"),
      elem("p", "Download each frame and select them together under Open a page."),
      list,
    );
    files.forEach((k) => list.append(button(k, () => save(k, owner.files[k].data), "")));
    dialog.append(button("Done", () => dialog.close()));
    dialog.onclose = () => dialog.remove();
    document.body.append(dialog);
    dialog.showModal();
  }
  async function draw(field) {
    const old = state.page;
    state.page = field;
    current = null;
    state.history = [];
    atlas.clear();
    site = null;
    seq++;
    $("inspector").hidden = true;
    $("history").replaceChildren();
    $("duration").textContent = "";
    $("answer").replaceChildren(
      elem("p", "Ask a question to see the marks returned by this model.", "caption"),
    );
    const items = field.page.flatMap((p) => [p.working.preview, p.observed.preview]);
    const names = [...new Set(items)];
    for (let j = 0; j < names.length; j += 4) {
      const part = names.slice(j, j + 4);
      await Promise.all(part.map(async (key) => atlas.set(key, await bitmap(field.files[key].data))));
    }
    const boxes = field.page.flatMap((p) => p.boxes || []);
    state.boxes = boxes.length === field.length ? boxes : null;
    const camera =
      { lines: "Line camera", scan: "Scan camera", marks: "Direct marks" }[field.camera] ||
      field.camera;
    $("input-kind").textContent = camera + " · " + (1000 * field.seconds).toFixed(0) + " ms";
    $("extent").textContent =
      field.length +
      " marks" +
      (field.changes.length ? " · " + field.changes.length + " edited" : "");
    $("offset").textContent = "0 – " + (field.length - 1);
    if (!old) {
      $("left").value = 0;
      $("right").value = Math.min(field.length, 512);
      $("left").max = field.length - 1;
      $("right").max = field.length;
    }
    $("surface").hidden = false;
    $("discard").disabled = false;
    $("empty").hidden = true;
    marks();
    highlight();
  }
  function crop(owner, k, c) {
    const img = atlas.get(owner.preview);
    const size = 32,
      cols = Math.min(16, owner.count);
    c.width = size;
    c.height = size;
    c.getContext("2d").drawImage(
      img,
      (k % cols) * size,
      Math.floor(k / cols) * size,
      size,
      size,
      0,
      0,
      size,
      size,
    );
  }
  function span(i) {
    if (!current) return false;
    const row = current.data.reply;
    return row.sites ? row.sites.includes(i) : i >= row.start && i < row.end;
  }
  function choose() {
    for (const b of $("marks").children) {
      const i = Number(b.dataset.site);
      b.classList.toggle("active", span(i));
      b.classList.toggle("picked", i === site);
    }
  }
  function marks() {
    const field = state.page;
    const nodes = document.createDocumentFragment();
    for (const p of field.page)
      for (let i = p.start; i < p.end; i++) {
        const b = button("", () => look(i), "");
        b.dataset.site = i;
        b.setAttribute("aria-label", "Inspect mark " + i);
        b.title = "Mark " + i;
        if (field.changes.includes(i)) b.classList.add("edited");
        const tile = elem("canvas");
        crop(p[layer], i - p.start, tile);
        b.append(tile);
        nodes.append(b);
      }
    $("marks").replaceChildren(nodes);
    choose();
  }
  function highlight(scroll = false) {
    const c = $("photograph"),
      ctx = c.getContext("2d");
    let boxes = state.boxes;
    if (state.paper) {
      c.width = state.paper.naturalWidth;
      c.height = state.paper.naturalHeight;
      ctx.drawImage(state.paper, 0, 0);
    } else {
      const columns = Math.min(24, state.page.length);
      c.width = columns * 32;
      c.height = Math.ceil(state.page.length / columns) * 32;
      boxes = [];
      ctx.fillStyle = "#fff";
      ctx.fillRect(0, 0, c.width, c.height);
      const stamp = elem("canvas");
      for (const p of state.page.page)
        for (let i = p.start; i < p.end; i++) {
          crop(p.observed, i - p.start, stamp);
          const x = (i % columns) * 32,
            y = Math.floor(i / columns) * 32;
          boxes.push([x, y, x + 32, y + 32]);
          ctx.drawImage(stamp, x, y);
        }
    }
    const selected = [];
    for (let i = 0; i < (boxes?.length || 0); i++) {
      if (!boxes[i] || (!span(i) && site !== i)) continue;
      const [x, y, x1, y1] = boxes[i];
      if (!(x1 > x && y1 > y)) continue;
      if (site !== i) selected.push([x, y, x1, y1]);
      if (focused) {
        ctx.fillStyle = site === i ? "#29967e4f" : "#ed8d2745";
        ctx.fillRect(x, y, x1 - x, y1 - y);
        ctx.fillStyle = site === i ? "#0b7e65" : "#c85519";
        ctx.fillRect(x, y1 - 1, x1 - x, Math.max(1, Math.round(c.width / 600)));
      }
    }
    const first = selected[0];
    const w = $("paper");
    if (scroll && first) {
      const scale = c.clientWidth / c.width;
      w.scrollTop = first[1] * scale - w.clientHeight / 3;
      w.scrollLeft = first[0] * scale - w.clientWidth / 3;
    }
    $("spatial").textContent = state.paper
      ? c.width + " × " + c.height + " px · " + (state.boxes ? "measured positions" : "image")
      : "Original marks arranged in rows";
    $("unmark").textContent = focused ? "Show unmarked" : "Show selection";
    $("unmark").disabled = !current && site === null;
  }
  function strip(container, caption, data, row) {
    if (!row?.count) return;
    const part = elem("section"),
      group = elem("div", "", "stripe"),
      line = elem("div", "", "ink");
    group.append(
      elem("b", caption),
      button("Save frames ↓", () => downloads(data, [row])),
    );
    const img = elem("img");
    img.src = url(data.files[row.preview].data);
    img.alt = caption;
    line.append(img);
    part.append(group, line);
    container.append(part);
  }
  function show(item) {
    const { data, action } = item;
    current = item;
    const r = data.reply,
      c = $("answer");
    c.replaceChildren();
    $("duration").textContent = (data.seconds * 1000).toFixed(1) + " ms";
    const m = r.spelling;
    if (!r.answer?.count) c.append(elem("p", "No marks returned.", "caption"));
    strip(
      c,
      action === "read"
        ? "Selected marks"
        : action === "fill"
          ? "Proposed replacements"
          : "Generated marks",
      data,
      r.answer,
    );
    if (m) {
      c.append(elem("h1", m.letters.map((s) => s ?? "□").join("")));
      if (m.holes.length)
        c.append(
          elem(
            "p",
            m.holes.length + " marks have no unique spelling. □ preserves their places.",
            "caption",
          ),
        );
    }
    strip(c, "Original cuts", data, r.source);
    strip(c, "Completed window", data, r.filled);
    const facts = [r.stop || r.status];
    if (Number.isInteger(r.start)) facts.push("positions " + r.start + " to " + (r.end - 1));
    if (Number.isFinite(r.probability))
      facts.push("selection mass " + (r.probability * 100).toFixed(2) + "%");
    c.append(elem("p", facts.join(" · "), "caption"));
    if (r.probability != null)
      c.append(
        elem(
          "p",
          "Selection mass is the model’s preference among spans, not a measure of correctness.",
          "caption",
        ),
      );
    if (m?.tokens) {
      const d = elem("details");
      d.append(elem("summary", "Native token IDs and EquiSymbol"), elem("code", m.tokens.join(" ")));
      if (m.field)
        d.append(
          button("Save Walsh packet ↓", () =>
            save(m.field, data.files[m.field].data, "application/octet-stream"),
          ),
        );
      c.append(d);
    }
    if (r.answer?.count)
      c.append(
        button("Open these marks as a new page →", () =>
          run("Reading the answer…", async () => {
            const frames = r.answer.frames.map((k) => data.files[k].data);
            await open({ frames });
          }),
        ),
      );
    const history = $("history");
    history.replaceChildren(elem("h2", "On this page"));
    for (const older of state.history) {
      const b = button(
        older.title,
        () => {
          chooseMode(older.action);
          $("prompt").value = older.title;
          show(older);
        },
        "",
      );
      b.setAttribute("aria-pressed", String(older === item));
      history.append(b);
    }
    focused = true;
    choose();
    highlight(true);
    const first = $("marks").querySelector(".active");
    if (first) $("marks").scrollTop = first.offsetTop - $("marks").firstChild.offsetTop;
  }
  function chooseMode(name) {
    if (mode !== name) $("prompt").value = "";
    mode = name;
    $("mode").textContent = {
      read: "Which marks in this passage answer your question?",
      write: "Generate new marks. The reply may be unrelated to the passage.",
      fill: "Which positions should be redrawn? Separate the numbers with commas.",
    }[name];
    $("prompt").placeholder = name === "fill" ? "1, 3, 7" : "Ask about something visible here…";
    $("send").textContent = { read: "Read page ↗", write: "Write reply ↗", fill: "Redraw ↗" }[
      name
    ];
    $("window").hidden = name === "read";
    $("alternates").hidden = name !== "read";
    for (const b of document.querySelectorAll("[data-action]"))
      b.setAttribute("aria-pressed", String(name === b.dataset.action));
  }
  async function ask() {
    const title = $("prompt").value.trim();
    if (!title) throw Error("Ask a question or select an example");
    const task = { op: mode, revision: state.page.revision, pictures_only: !$("spell").checked };
    if (mode === "fill") {
      if (!/^\d+(?:[\s,]+\d+)*$/.test(title)) throw Error("Give one or more positions");
      task.sites = title.split(/[\s,]+/).map(Number);
    } else task.question = { text: title };
    if (mode !== "read") task.window = [Number($("left").value), Number($("right").value)];
    const data = await request(task);
    const item = { data, title, action: mode };
    state.history.unshift(item);
    state.history.length = Math.min(8, state.history.length);
    show(item);
  }
  async function open(source, questions = []) {
    const paper = source.image ? await bitmap(source.image) : null;
    const field = await request({ op: "open", source });
    fresh();
    state = { paper };
    focused = true;
    $("paper").classList.remove("zoom");
    $("paper").scrollTop = 0;
    $("paper").scrollLeft = 0;
    $("marks").scrollTop = 0;
    chooseMode("read");
    for (const q of questions)
      $("alternates").append(
        button(q, () => {
          $("prompt").value = q;
          run("Reading the selected question…", ask);
        }),
      );
    $("prompt").value = questions[0] || "";
    await draw(field);
    if (questions.length) await ask();
    else $("prompt").focus();
  }
  async function demo(name) {
    const spec = demos[name];
    let image;
    if (spec.line) image = printPage(spec.line);
    else {
      const r = await fetch("/print.png");
      if (!r.ok) throw Error("The optional printed example is unavailable");
      image = await readFile(await r.blob());
    }
    await open({ image }, spec.qs);
  }
  async function look(i) {
    const token = ++seq;
    site = i;
    focused = true;
    choose();
    highlight(true);
    const revision = state.page.revision;
    try {
      const out = await request({ op: "inspect", at: i, revision });
      if (token !== seq) return;
      $("original").src = url(out.observed.png);
      $("proposal").src = url(out.working.png);
      $("which").textContent = "Mark " + i;
      const box = state.boxes?.[i];
      $("coords").textContent =
        out.observed.width +
        " × " +
        out.observed.height +
        " px" +
        (box ? " · [" + box.join(", ") + "]" : "");
      $("undo").disabled = !state.page.changes.includes(i);
      $("replacement").value = "";
      $("inspector").hidden = false;
    } catch (e) {
      if (token === seq) issue(e.message);
    }
  }
  async function change(put) {
    const at = site,
      old = state.page.revision;
    const data = await request({ op: "edit", revision: old, edits: [{ at, put }] });
    await draw(data);
    await look(at);
  }
  function bind() {
    $("add").onclick = () => {
      format();
      $("picker").showModal();
    };
    $("help").onclick = () => $("manual").showModal();
    for (const b of document.querySelectorAll("[data-dismiss]"))
      b.onclick = () => b.closest("dialog").close();
    for (const b of document.querySelectorAll("[data-demo]"))
      b.onclick = () => run("Finding marks and reading the page…", () => demo(b.dataset.demo));
    $("encoding").onchange = format;
    $("load").onsubmit = (e) => {
      e.preventDefault();
      $("picker").close();
      run("Reading the page…", async () => open(await input()));
    };
    $("inquiry").onsubmit = (e) => {
      e.preventDefault();
      run("Reading the working stream…", ask);
    };
    $("prompt").onkeydown = (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        $("inquiry").requestSubmit();
      }
    };
    $("photograph").onclick = () => {
      $("paper").classList.toggle("zoom");
      highlight(true);
    };
    $("unmark").onclick = () => {
      focused = !focused;
      highlight();
    };
    $("discard").onclick = () =>
      run("Clearing this page…", async () => {
        const revision = state.page.revision;
        try {
          await request({ op: "close", revision });
        } finally {
          fresh();
        }
      });
    for (const b of document.querySelectorAll("[data-action]"))
      b.onclick = () => chooseMode(b.dataset.action);
    for (const b of document.querySelectorAll("[data-layer]"))
      b.onclick = () => {
        for (const item of document.querySelectorAll("[data-layer]"))
          item.setAttribute("aria-pressed", String(b === item));
        layer = b.dataset.layer;
        marks();
      };
    $("done").onclick = () => {
      site = null;
      seq++;
      choose();
      highlight();
      $("inspector").hidden = true;
    };
    $("undo").onclick = () => run("Restoring the observed reading…", () => change(null));
    $("swap").onclick = () => $("insert").click();
    $("insert").onchange = (e) => {
      const file = e.target.files[0];
      e.target.value = "";
      if (file)
        run("Replacing the working mark…", async () => change({ mark: await readFile(file) }));
    };
    $("revise").onsubmit = (e) => {
      e.preventDefault();
      run("Replacing the working mark…", () => change({ text: $("replacement").value }));
    };
    $("export").onclick = () =>
      downloads(
        state.page,
        state.page.page.map((s) => s[layer]),
      );
    document.addEventListener("paste", (e) => {
      if (document.querySelector("dialog[open]")) return;
      const photo = [...e.clipboardData.files].find((f) => f.type.startsWith("image/"));
      if (photo) {
        e.preventDefault();
        run("Opening a pasted image…", async () => open({ image: await readFile(photo) }));
      }
    });
  }
  bind();
  run("Loading the model and reading the example…", async () => {
    const m = await request({ op: "model" });
    $("model").textContent = (m.parameters / 1e6).toFixed(2) + "M · " + m.device.toUpperCase();
    $("version").textContent = m.kind + " · " + m.digest.slice(0, 12);
    document.querySelector('[data-action="fill"]').hidden = !m.can_fill;
    const sample = new URLSearchParams(location.search).get("sample");
    if (sample === "empty") {
      fresh();
      return;
    }
    await demo(Object.hasOwn(demos, sample) ? sample : "letter");
  });
})();
