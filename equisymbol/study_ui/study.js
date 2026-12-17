"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const node = (tag, text = "", style = "") => {
    const el = document.createElement(tag);
    el.textContent = text;
    if (style) el.className = style;
    return el;
  };
  const show = (id, on = true) => ($(id).hidden = !on);
  const label = (id, str) => ($(id).textContent = str);
  const pressed = (el, on) => el.setAttribute("aria-pressed", String(!!on));
  const png = (x) => "data:image/png;base64," + x;
  let m, page, answer, sourceImage, revision, questionFile;
  let inputMode = "image",
    task = "source",
    customFile = null;
  let busy = false,
    books = false,
    which = "page",
    format = "page",
    pick = null,
    highlight = null,
    title = null;

  const normal = () => page?.streams.page;
  const paper = () => page?.streams.observed || normal();
  const original = (s) => s === "observed";
  const section = () => "marks " + (highlight[0] + 1) + "–" + highlight[1];
  const request = async (data) => {
    const reply = await fetch("/page", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    let body;
    try {
      body = await reply.json();
    } catch {
      throw Error("No reply from the local reader. Check that the model is open.");
    }
    if (!reply.ok) throw Error(body.error || "The reader could not accept that input.");
    return body;
  };
  function alertUser(message) {
    label("warning", message || "");
    show("warning", !!message);
    if (message) $("warning").scrollIntoView({ block: "nearest" });
  }
  function status(text) {
    label("state", text);
  }
  function controls() {
    const text = !!$("query").value.trim();
    $("submit").disabled = busy || !m || (!text && !questionFile) || (!books && !revision);
    $("here").disabled = busy || !page;
    $("books").disabled = busy || !m?.catalogue;
    for (const k of [
      "attach",
      "open",
      "clear",
      "start",
      "example",
      "reuse",
      "apply",
      "uploadMark",
      "method",
      "unpick",
      "restore",
      "import",
    ]) {
      $(k).disabled = busy || !m;
    }
    $("query").readOnly = busy;
    $("restore").disabled = busy || pick == null || !page?.changes.includes(pick);
    $("copy").disabled = answer?.streams.answer?.text == null;
    $("compose").disabled = !m?.composition;
    $("method").title = m?.composition
      ? "Choose the kind of answer"
      : "The trained assembly option needs a separate writer checkpoint.";
    show("books", !!m?.catalogue);
    show("here", !!m?.catalogue);
    show("clear", !!page || !!title);
    pressed($("books"), books);
    pressed($("here"), !books && !!page);
    $("query").placeholder = books
      ? "Ask about a word or a character…"
      : page
        ? "Ask about this page…"
        : "Open a source to ask a question";
    show("windowBox", page && !books && $("method").value !== "find");
    label(
      "methodInfo",
      {
        find: "The reader selects one continuous passage. The highlight shows the evidence it used. Check the wording against the source.",
        compose:
          "The writer assembles a response from glyphs. Each step shows one possible source for its marks.",
        generate:
          "The model writes a new sequence of glyphs. Its output can repeat phrases or introduce unsupported claims.",
      }[$("method").value],
    );
  }
  async function run(note, fn) {
    if (busy) return;
    busy = true;
    document.body.classList.add("busy");
    alertUser("");
    status(note);
    label("time", "");
    controls();
    let start = performance.now();
    try {
      await fn();
      const elapsed = (performance.now() - start) / 1000;
      label("time", elapsed.toFixed(2) + " s · including transfer");
    } catch (err) {
      status("Ready to try again.");
      alertUser(err.message || "Unable to read that input.");
    } finally {
      busy = false;
      document.body.classList.remove("busy");
      controls();
    }
  }
  function setMode(v) {
    books = !!v;
    controls();
    status(
      books
        ? "A new question looks up a title in the local catalogue."
        : "Using the current page for follow-up questions.",
    );
    $("query").focus();
    $("query").select();
  }
  function partImage(mark, desc = "Glyph") {
    const img = node("img");
    img.src = png(mark.png);
    img.alt = desc;
    img.draggable = false;
    return img;
  }
  function setBits(id, s, channel) {
    const info = [
      s.count.toLocaleString() + " marks",
      s.symbols.length.toLocaleString() + " addresses",
      s.unlabelled.length + " picture positions",
    ];
    const bank = channel.bank_base;
    const line = s.symbols.map((k) => (k >= bank ? "[" + k + "]" : String(k))).join(" ");
    if (s.unlabelled.length) info.push("Brackets identify shapes in this file.");
    label(
      id,
      info.join(" · ") +
        "\n\n" +
        line +
        "\n\n" +
        s.packet_bytes.toLocaleString() +
        " bytes   •   " +
        s.corrected +
        " corrected\nSHA-256 " +
        s.sha256,
    );
  }
  function save(s, kind) {
    if (!s) return;
    const data = Uint8Array.from(atob(s.packet), (c) => c.charCodeAt(0));
    const url = URL.createObjectURL(new Blob([data], { type: "application/octet-stream" }));
    const a = node("a");
    a.href = url;
    a.download = kind + "-" + s.fingerprint.slice(0, 9) + ".eqg";
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }
  function paintFlow(el, data, s, glyphs, interactive = false) {
    const bundle = document.createDocumentFragment();
    el.classList.toggle("ink", glyphs);
    let word = null;
    const edited = new Set(data.changes || []);
    for (let i = 0; i < s.order.length; i++) {
      const z = data.shapes[s.order[i]];
      const char = z.text;
      const picture = glyphs || char == null;
      const tag = node("span", picture ? "" : char, "mark");
      if (interactive) {
        tag.dataset.at = i;
        tag.setAttribute("role", "button");
        tag.tabIndex = i === (pick ?? 0) ? 0 : -1;
        if (edited.has(i)) tag.classList.add("edited");
        if (i === pick) tag.classList.add("active");
        if (highlight && i >= highlight[0] && i < highlight[1]) tag.classList.add("hit");
        tag.title = "Mark " + (i + 1);
        tag.setAttribute("aria-label", tag.title + (char == null ? " · picture" : " · " + char));
      }
      if (picture) {
        tag.classList.add("graph");
        tag.append(partImage(z, char || "Pictured mark " + (i + 1)));
      }
      if (!picture && char === "\n") {
        tag.textContent = "↵";
        tag.classList.add("new");
        bundle.append(tag, node("br"));
        word = null;
      } else if (!picture && /^[a-zA-Z0-9'’]$/.test(char)) {
        if (!word) {
          word = node("span", "", "word");
          bundle.append(word);
        }
        word.append(tag);
      } else {
        word = null;
        bundle.append(tag);
        if (glyphs && char === "\n") bundle.append(node("i", "", "br"));
      }
    }
    el.replaceChildren(bundle);
  }
  function paintImage() {
    const cv = $("scan"),
      ctx = cv.getContext("2d");
    cv.width = sourceImage.naturalWidth;
    cv.height = sourceImage.naturalHeight;
    ctx.drawImage(sourceImage, 0, 0);
    const area = (i, select) => {
      const [a, b, c, d] = page.boxes[i];
      ctx.lineWidth = Math.max(1.5, cv.width / 590);
      ctx.strokeStyle = select ? "#007862" : "#d38202";
      ctx.fillStyle = select ? "#04866039" : "#ffbd323f";
      ctx.fillRect(a, b, c - a, d - b);
      if (select) ctx.strokeRect(a, b, c - a, d - b);
    };
    if (highlight) for (let i = highlight[0]; i < highlight[1]; i++) area(i, false);
    if (pick != null) area(pick, true);
  }
  function showMarks() {
    if (!page) return;
    const photo = !!(sourceImage && page.boxes);
    if (!photo && which === "photo") which = "page";
    for (const b of $("tabs").children) {
      b.hidden = b.dataset.view === "photo" && !photo;
      pressed(b, b.dataset.view === which);
    }
    const observed = original(which) || which === "photo";
    const s = observed ? paper() : normal();
    show("scan", which === "photo");
    show("flow", which !== "photo");
    if (which === "photo") paintImage();
    else paintFlow($("flow"), page, s, which !== "page", true);
    const meta = [s.count.toLocaleString() + " marks", s.unlabelled.length + " image-only"];
    if (page.changes.length) meta.push(page.changes.length + " edits");
    label("pageStats", meta.join(" · "));
    setBits("sourceCodes", s, page.channel);
    show("go", !!highlight);
    $("savePage").onclick = () => save(s, observed ? "original" : "page");
  }
  function jump(index) {
    if (!page) return;
    const box = $("viewport");
    if (which === "photo") {
      const top = (page.boxes[index][1] / $("scan").height) * $("scan").clientHeight;
      box.scrollTop = Math.max(0, top - box.clientHeight * 0.35);
    } else {
      const el = $("flow").querySelector('[data-at="' + index + '"]');
      if (el)
        box.scrollTop +=
          el.getBoundingClientRect().top -
          box.getBoundingClientRect().top -
          box.clientHeight * 0.38;
    }
  }
  function inspect(i, focus = false) {
    if (!page || busy) return;
    if (i != null && (i < 0 || i >= normal().count)) return;
    pick = i;
    show("inspect", i != null);
    if (i != null) {
      const before = page.shapes[paper().order[i]],
        after = page.shapes[normal().order[i]];
      $("before").src = png(before.png);
      $("after").src = png(after.png);
      label(
        "position",
        "Mark " +
          (i + 1) +
          "   ·   " +
          (after.text == null
            ? "No text spelling"
            : after.text === " "
              ? "Space"
              : Array.from(after.text)
                  .map((c) => "U+" + c.codePointAt(0).toString(16).toUpperCase().padStart(4, "0"))
                  .join(" ")),
      );
      $("replace").value = "";
    }
    if (which === "photo") paintImage();
    else {
      for (const prev of $("flow").querySelectorAll(".active,[tabindex='0']")) {
        prev.classList.remove("active");
        prev.tabIndex = -1;
      }
      const el = $("flow").querySelector('[data-at="' + (i ?? 0) + '"]');
      if (el) {
        el.tabIndex = 0;
        if (i != null) el.classList.add("active");
        if (focus) el.focus();
      }
    }
    controls();
  }
  function showAnswer() {
    const has = !!answer?.streams.answer?.count;
    show("answered", has);
    show("pending", !has);
    show("saveReply", has);
    if (!has) return;
    const s = original(format) ? answer.streams.evidence : answer.streams.answer;
    for (const b of $("formats").children) {
      b.hidden = b.dataset.mode === "observed" && !answer.streams.evidence;
      pressed(b, b.dataset.mode === format);
    }
    paintFlow($("reply"), answer, s, format !== "page");
    setBits("targetCodes", s, answer.channel);
    $("saveReply").onclick = () => save(s, original(format) ? "evidence" : "answer");
    const stats = [
      s.count + " marks",
      s.unlabelled.length + " image-only",
      answer.stop || answer.status,
    ];
    if (highlight) stats.push(section());
    if (answer.windows) stats.push(answer.windows.length + " fields · " + answer.method);
    if (answer.status !== "ok") stats.push(answer.status);
    label("resultStats", stats.join(" · "));
    show("steps", !!answer.steps);
    $("decisions").replaceChildren();
    for (const s of answer.steps || []) {
      const button = node(
        "button",
        s.kind +
          " · " +
          (s.addresses || 1) +
          " possible addresses · " +
          (100 * s.probability).toFixed(1) +
          "%",
      );
      const entry = s.witness.find((x) => x.field === "page");
      if (entry) {
        button.textContent += " · page " + (entry.begin + 1) + "–" + entry.end;
        button.onclick = () => {
          highlight = [answer.window[0] + entry.begin, answer.window[0] + entry.end];
          showMarks();
          jump(highlight[0]);
        };
      } else button.disabled = true;
      $("decisions").append(button);
    }
  }
  function resetAnswer() {
    highlight = answer = null;
    format = "page";
    label("pending", "The page is open. Ask a question above.");
    label("replyKind", "Model reply");
    label("answerTitle", "Answer");
    $("reply").replaceChildren();
    $("targetCodes").replaceChildren();
    $("decisions").replaceChildren();
    $("saveReply").onclick = null;
    $("addresses").open = false;
    showAnswer();
  }
  function selected(data) {
    title = data?.streams.title || null;
    show("selection", !!title);
    if (!title) return;
    paintFlow($("title"), data, title, false);
    label(
      "found",
      data.status === "no_page"
        ? "No entry for this title in the loaded catalogue."
        : "Catalogue match · " + (100 * data.selection.probability).toFixed(1) + "% title score",
    );
  }
  function reset() {
    selected(null);
    revision = page = sourceImage = pick = null;
    resetAnswer();
    show("workspace", false);
    show("welcome");
    $("flow").replaceChildren();
    $("title").replaceChildren();
    $("sourceCodes").replaceChildren();
    $("savePage").onclick = null;
    $("scan").width = 1;
    $("scan").height = 1;
    for (const k of ["before", "after"]) $(k).removeAttribute("src");
  }
  function keep(data, photo, edit = false) {
    revision = data.revision;
    if (!edit) selected(data);
    if (data.status !== "ok") {
      if (data.status === "no_page") {
        reset();
        selected(data);
        status("The model selected a title but could not open a source.");
        return false;
      }
      throw Error(data.status);
    }
    sourceImage = photo;
    resetAnswer();
    page = data;
    if (!edit) {
      pick = null;
      which = photo && data.boxes ? "photo" : "page";
    }
    const n = normal().count;
    label(
      "heading",
      title?.text || (sourceImage ? "Your image" : title ? "Book entry" : "Your page"),
    );
    $("begin").max = $("end").max = n;
    $("begin").value = 1;
    $("end").value = n;
    show("workspace");
    show("welcome", false);
    show("inspect", false);
    $("pageCodes").open = false;
    showMarks();
    if (edit && pick != null) jump(pick);
    else $("viewport").scrollTop = 0;
    books = false;
    status("Page ready. Choose a mark to inspect the model’s reading.");
    return true;
  }
  function blink() {
    if (highlight) jump(highlight[0]);
  }
  async function ask() {
    const req = questionFile || { text: $("query").value };
    if (!questionFile && !req.text.trim()) throw Error("Enter a question.");
    if (books) {
      const found = await request({ op: "lookup", question: req });
      if (!keep(found, null)) return;
      status("Reading the selected article…");
    }
    if (!revision) throw Error("Open a page first.");
    const op = $("method").value;
    let message = { op, revision, question: req };
    if (op !== "find") {
      const a = Number($("begin").value),
        b = Number($("end").value);
      if (!Number.isInteger(a) || !Number.isInteger(b) || a < 1 || b < a || b > normal().count)
        throw Error("Choose an interval inside this page.");
      message.window = [a - 1, b];
    }
    resetAnswer();
    pick = null;
    show("inspect", false);
    showMarks();
    answer = await request(message);
    label(
      "replyKind",
      { find: "Selected region", compose: "Assembled stream", generate: "Free generation" }[op],
    );
    if (Number.isInteger(answer.start) && answer.end > answer.start)
      highlight = [answer.start, answer.end];
    if (answer.status === "field_limit") {
      label(
        "pending",
        "The page and question contain " +
          answer.marks +
          " marks. This version can read up to " +
          answer.limit +
          " at once. You can still view and save the full entry.",
      );
      status("This page exceeds the reader’s window.");
      return;
    }
    if (!answer.streams.answer?.count)
      label(
        "pending",
        "No visible reply. The model returned " + (answer.stop || answer.status) + ".",
      );
    format = "page";
    showMarks();
    showAnswer();
    blink();
    status(
      op === "find"
        ? highlight
          ? "Check the selected region against the source."
          : "The reader did not select a region."
        : "The returned stream is shown without correction.",
    );
  }
  function submit() {
    run(books ? "Locating the title…" : "Reading the page…", ask);
  }

  function resize() {
    $("query").style.height = "auto";
    $("query").style.height = Math.min(180, $("query").scrollHeight + 1) + "px";
    controls();
  }
  function say(text = "") {
    questionFile = null;
    show("attachment", false);
    $("attachment").replaceChildren();
    show("query");
    $("query").value = text;
    label("attach", "Image or glyphs");
    resize();
  }
  async function openSource(value) {
    let photo = null;
    if (value.image) {
      photo = new Image();
      photo.src =
        "data:image/" +
        (value.image.startsWith("/9j/") ? "jpeg" : "png") +
        ";base64," +
        value.image;
      await photo.decode();
    }
    const data = await request({ op: "load", source: value });
    keep(data, photo);
    say();
  }
  const fileToData = (f) =>
    new Promise((resolve, reject) => {
      const reader = new FileReader();
      if (f.size < 1 || f.size > 24 * 1024 * 1024) {
        reject(Error("Choose a file of up to 24 MiB."));
        return;
      }
      reader.onload = () => resolve(reader.result.split(",")[1]);
      reader.onerror = () => reject(Error("Unable to open file."));
      reader.readAsDataURL(f);
    });
  function pickFile(f) {
    if (!f) return;
    customFile = f;
    label("filename", f.name + " · " + Math.ceil(f.size / 1024).toLocaleString() + " KiB");
  }
  function pickType(type) {
    inputMode = type;
    customFile = null;
    const typed = type === "text" || type === "tokens";
    for (const b of $("sources").children) pressed(b, b.dataset.type === type);
    label(
      "hint",
      {
        text: "Paste a complete text. Each sign becomes a picture for the reader.",
        image:
          "Choose a PNG or JPEG of printed text. The camera finds the lines and cuts each sign automatically.",
        mark: "The whole image becomes a single glyph. Its original pixels stay in the stream.",
        packet:
          "Open a local .eqg file from this desk. It retains anonymous pictures alongside text.",
        tokens:
          "Paste native token numbers, separated by commas or spaces. A token can contain several marks.",
      }[type],
    );
    show("paste", typed);
    show("drop", !typed);
    show("error", false);
    $("paste").value = "";
    $("file").value = "";
    label("filename", "Drop a file here or browse");
    $("file").accept = type === "packet" ? ".eqg" : "image/png,image/jpeg";
  }
  function dialog(kind, preferred) {
    if (busy) return;
    task = kind;
    for (const b of $("sources").children) b.hidden = task === "edit" && b.dataset.type !== "mark";
    label(
      "uploadTitle",
      { source: "Open a page", question: "Ask with an image", edit: "Replace one mark" }[task],
    );
    label("import", { source: "Open page", question: "Use for question", edit: "Replace" }[task]);
    pickType(preferred);
    $("upload").showModal();
    if (preferred === "text") $("paste").focus();
  }
  async function change(put) {
    if (pick == null) throw Error("Select one glyph.");
    const updated = await request({ op: "revise", revision, at: pick, put });
    keep(updated, sourceImage, true);
    const newMark = page.shapes[normal().order[pick]];
    $("after").src = png(newMark.png);
    $("replace").value = "";
    label("position", "Mark " + (pick + 1) + (newMark.text == null ? " · No text spelling" : ""));
    show("inspect");
    status("Working glyph updated. Ask again to see the effect.");
  }
  async function useSource() {
    let value;
    try {
      if (inputMode === "tokens") {
        const txt = $("paste").value.trim();
        const field = txt.startsWith("[")
          ? JSON.parse(txt)
          : txt.split(/[,\s]+/).map((n) => (/^\d+$/.test(n) ? Number(n) : NaN));
        if (
          !Array.isArray(field) ||
          !field.length ||
          !field.every((i) => Number.isSafeInteger(i) && i >= 0)
        )
          throw Error("Supply a list of native token numbers.");
        value = { tokens: field };
      } else if (inputMode === "text") {
        if (!$("paste").value.trim()) throw Error("Type or paste a page.");
        value = { text: $("paste").value };
      } else {
        if (!customFile) throw Error("Select a file to continue.");
        value = { [inputMode]: await fileToData(customFile) };
      }
    } catch (error) {
      label("error", error.message);
      show("error");
      return;
    }
    $("upload").close();
    if (task === "source") return run("Opening the complete source…", () => openSource(value));
    if (task === "edit") return run("Replacing one working mark…", () => change(value));
    else if (inputMode === "text") say(value.text);
    else {
      questionFile = value;
      const remove = node("button", "Remove", "text");
      remove.onclick = () => say();
      $("attachment").replaceChildren(
        document.createTextNode((customFile ? customFile.name : "Native IDs") + "   "),
        remove,
      );
      show("query", false);
      show("attachment");
      label("attach", "Change input");
      controls();
    }
  }
  $("query").oninput = resize;
  $("query").onkeydown = (e) => {
    if (e.key === "Enter" && !e.isComposing && !e.shiftKey) {
      e.preventDefault();
      if (!$("submit").disabled) submit();
    }
  };
  $("books").onclick = () => setMode(true);
  $("here").onclick = () => setMode(false);
  $("method").onchange = controls;
  $("open").onclick = $("start").onclick = () => dialog("source", "text");
  $("attach").onclick = () => dialog("question", "image");
  $("uploadMark").onclick = () => dialog("edit", "mark");
  $("cancel").onclick = () => $("upload").close();
  $("import").onclick = useSource;
  $("guide").onclick = () => $("info").showModal();
  $("ok").onclick = () => $("info").close();
  for (const b of $("tabs").children)
    b.onclick = () => {
      which = b.dataset.view;
      showMarks();
      if (pick != null) jump(pick);
      else if (highlight) blink();
    };
  for (const b of $("formats").children)
    b.onclick = () => {
      format = b.dataset.mode;
      showAnswer();
    };
  for (const b of $("sources").children) b.onclick = () => pickType(b.dataset.type);
  $("file").onchange = () => pickFile($("file").files[0]);
  $("drop").ondragover = (e) => {
    e.preventDefault();
    $("drop").classList.add("over");
  };
  $("drop").ondragleave = () => $("drop").classList.remove("over");
  $("drop").ondrop = (e) => {
    e.preventDefault();
    $("drop").classList.remove("over");
    pickFile(e.dataTransfer.files[0]);
  };
  $("upload").onpaste = (e) => {
    const f = e.clipboardData?.files?.[0];
    if (f) {
      e.preventDefault();
      if (!["mark", "image"].includes(inputMode)) pickType("image");
      pickFile(f);
    }
  };
  $("submit").onclick = submit;
  $("flow").onclick = (e) => {
    const t = e.target.closest("[data-at]");
    if (t) inspect(+t.dataset.at);
  };
  $("flow").onkeydown = (e) => {
    const t = e.target.closest("[data-at]");
    if (!t) return;
    const i = +t.dataset.at;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      inspect(i + (e.key === "ArrowRight" ? 1 : -1), true);
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      inspect(i);
    } else if (e.key === "Escape") inspect(null);
  };
  $("scan").onclick = (e) => {
    if (!page || !page.boxes) return;
    const rect = $("scan").getBoundingClientRect(),
      x = ((e.clientX - rect.left) * $("scan").width) / rect.width,
      y = ((e.clientY - rect.top) * $("scan").height) / rect.height;
    let smallest = Infinity,
      hit = null;
    page.boxes.forEach(([a, b, c, d], i) => {
      if (a <= x && x < c && b <= y && y < d) {
        const dist = Math.hypot((a + c) * 0.5 - x, (b + d) * 0.5 - y);
        if (dist < smallest) {
          smallest = dist;
          hit = i;
        }
      }
    });
    inspect(hit);
  };
  $("go").onclick = () => {
    blink();
    $("viewport").scrollIntoView({ block: "nearest" });
  };
  $("unpick").onclick = () => inspect(null);
  $("apply").onclick = () => run("Updating one mark…", () => change({ text: $("replace").value }));
  $("replace").onkeydown = (e) => {
    if (e.key === "Enter" && !e.isComposing) $("apply").click();
  };
  $("restore").onclick = () => run("Restoring the camera’s reading…", () => change(null));
  $("reuse").onclick = () =>
    run("Reopening the answer as a glyph stream…", () =>
      openSource({ packet: answer.streams.answer.packet }),
    );
  $("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText(answer.streams.answer.text);
      status("Copied the model’s text.");
    } catch {
      alertUser("Clipboard access is unavailable. Select the displayed text to copy it.");
    }
  };
  $("clear").onclick = () =>
    run("Closing this page…", async () => {
      try {
        if (revision) await request({ op: "close", revision });
      } finally {
        reset();
        say();
        books = !!m.catalogue;
        status("Cleared your local page.");
      }
    });
  async function example() {
    const raw = await fetch("/print.png");
    if (!raw.ok) throw Error("This installation lacks the example image.");
    await openSource({ image: await fileToData(await raw.blob()) });
    say("Who wore a coat?");
    status("This example supplies a question. Ask to run the model or type a different one.");
  }
  $("example").onclick = () => run("Reading the original example…", example);
  async function init() {
    controls();
    try {
      m = await request({ op: "model" });
      label("model", (m.parameters / 1e6).toFixed(2) + "M · " + m.device.toUpperCase());
      $("model").classList.add("ready");
      label(
        "version",
        m.kind +
          " · " +
          m.digest.slice(0, 12) +
          (m.catalogue ? " · " + m.edition + " catalogue" : ""),
      );
      books = m.catalogue;
      if (books)
        label(
          "introline",
          "Ask about a word, or open an entire page. The model can show the exact marks it used, including pictures that have no text spelling.",
        );
      else
        label(
          "introline",
          "Use a photo of printed lines, a passage or a glyph stream. Select any mark to compare the input with the reader’s interpretation.",
        );
      status(
        books ? "The model will choose a title from your question." : "Add a source to begin.",
      );
      controls();
      const sample = new URL(location.href).searchParams.get("sample");
      if (sample === "print") await run("Reading the original example…", example);
    } catch (error) {
      alertUser(error.message);
      status("Local reader unavailable.");
    }
  }
  init();
})();
