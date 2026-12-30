"use strict";
(() => {
  const el = (id) => document.getElementById(id),
    visible = (id, show) => {
      el(id).hidden = !show;
    };
  const state = (kind, text) => {
    el("status").dataset.state = kind;
    el("status").textContent = text;
  };
  const put = (id, text) => {
    el(id).textContent = text;
  };
  const clearCanvas = (c) => {
    c.width = 1;
    c.height = 1;
  };
  const printable = (s) => s.replaceAll("\uFFFC", "□");
  let ready = false,
    busy = false,
    reader = null,
    loading = 0,
    last;
  const panels = ["p", "q"];
  const fields = { p: null, q: null },
    marks = { p: 0, q: 0 };
  const sizes = { p: 4096, q: 256 };
  const refs = new Set();
  function error(message) {
    visible("empty", false);
    visible("error", true);
    put("error", message);
    put("elapsed", "");
    if (innerWidth < 801) el("error").scrollIntoView({ block: "nearest" });
  }
  function controls() {
    el("ask").disabled = busy || !ready || loading > 0;
    for (const n of [
      "ptext",
      "qtext",
      "pchoose",
      "qchoose",
      "premove",
      "qremove",
      "pedit",
      "clear",
    ])
      el(n).disabled = busy;
    if (ready)
      state(busy ? "loading" : "ready", busy ? "Reading" : "On device");
  }
  function highlight(id, s, a, b) {
    const container = el(id);
    container.replaceChildren();
    if (a === null) {
      container.textContent = printable(s);
      return;
    }
    let m = document.createElement("mark");
    m.textContent = printable(s.slice(a, b));
    container.append(printable(s.slice(0, a)), m, printable(s.slice(b)));
  }
  function display(k, rects = []) {
    const item = fields[k],
      canvas = el(k + "view");
    const pic = item?.kind === "image";
    visible(k + "stage", !!item);
    visible(k + "remove", !!item);
    visible(k + "text", !item);
    visible(k + "view", pic);
    if (k === "p")
      visible(
        "pdrop",
        !item && !el("ptext").value && !el("ptext").matches(":focus"),
      );
    if (pic) {
      const image = item.image;
      canvas.width = image.width;
      canvas.height = image.height;
      let ctx = canvas.getContext("2d");
      ctx.putImageData(image, 0, 0);
      if (rects.length) {
        ctx.globalCompositeOperation = "multiply";
        ctx.fillStyle = "#ffdc7b";
        for (const [x, y, r, b, , gap] of rects)
          if (!gap) ctx.fillRect(x, y, r - x, b - y);
        ctx.globalCompositeOperation = "source-over";
        ctx.fillStyle = "#ad5916";
        const s = Math.max(1, Math.round(image.width / 680));
        for (const [x, , r, b, , gap] of rects)
          if (!gap) ctx.fillRect(x, Math.min(image.height - s, b), r - x, s);
        const port = el(k + "scroller");
        requestAnimationFrame(() => {
          port.scrollTop =
            (rects[0][1] * canvas.clientHeight) / canvas.height -
            port.clientHeight * 0.35;
        });
      }
    } else clearCanvas(canvas);
    const n = el(k + "text").value.length;
    el(k + "info").classList.toggle("bad", !item && n > sizes[k]);
    put(
      k + "info",
      item
        ? item.kind === "image"
          ? item.image.width + " × " + item.image.height + " px"
          : "EquiSymbol stream"
        : n.toLocaleString("en-US") +
            " / " +
            sizes[k].toLocaleString("en-US") +
            " glyphs",
    );
  }
  function clear() {
    last = null;
    el("reply").removeAttribute("data-readout");
    if (fields.q) put("qname", fields.q.filename);
    for (const n of [
      "pviewtext",
      "transcript",
      "question",
      "post",
      "location",
      "answer",
      "kind",
      "elapsed",
      "codes",
    ])
      put(n, "");
    for (const n of ["glyphs", "cuts"]) clearCanvas(el(n));
    for (const n of ["reply", "evidence", "pviewtext", "pedit", "error"])
      visible(n, false);
    visible("empty", true);
    el("evidence-box").open = false;
    for (const k of panels) display(k);
  }
  function remove(k) {
    ++marks[k];
    fields[k] = null;
    el(k + "file").value = "";
    put(k + "name", "");
    clear();
  }
  async function useFile(k, file) {
    if (busy || !file) return;
    const token = ++marks[k];
    loading++;
    controls();
    clear();
    try {
      if (file.size > 40e6 || file.size === 0)
        throw Error("Choose a nonempty file up to 40 MB.");
      let item = null,
        text = "";
      if (/\.eqg$/i.test(file.name))
        item = { kind: "eqg", buffer: await file.arrayBuffer() };
      else if (/\.txt$/i.test(file.name) || file.type === "text/plain") {
        if (file.size > 32000) throw Error("Select a shorter text file.");
        text = await file.text();
      } else {
        if (
          !/\.(png|jpe?g|webp|bmp|avif)$/i.test(file.name) &&
          !/^image\/(png|jpeg|webp|bmp|avif)$/.test(file.type)
        )
          throw Error("Choose an image, an EQG stream or a TXT file.");
        const bitmap = await createImageBitmap(file);
        try {
          const w = bitmap.width,
            h = bitmap.height;
          if (w * h > 16e6 || w < 2 || h < 2 || Math.max(w, h) > 16000)
            throw Error("Choose a smaller picture up to 16 megapixels.");
          const tmp = document.createElement("canvas");
          tmp.width = w;
          tmp.height = h;
          const cx = tmp.getContext("2d");
          cx.fillStyle = "white";
          cx.fillRect(0, 0, w, h);
          cx.drawImage(bitmap, 0, 0);
          item = { kind: "image", image: cx.getImageData(0, 0, w, h) };
          clearCanvas(tmp);
        } finally {
          bitmap.close();
        }
      }
      if (token !== marks[k]) return;
      el(k + "text").value = text;
      if (item) item.filename = file.name;
      fields[k] = item;
      put(k + "name", file.name);
      clear();
    } catch (err) {
      if (marks[k] === token) error("Could not open this file. " + err.message);
    } finally {
      loading--;
      controls();
      el(k + "file").value = "";
    }
  }
  for (const k of panels) {
    const box = el(k + "field"),
      input = el(k + "file"),
      text = el(k + "text");
    el(k + "choose").onclick = () => input.click();
    el(k + "remove").onclick = () => {
      remove(k);
      text.focus();
    };
    input.onchange = () => useFile(k, input.files[0]);
    text.oninput = () => {
      ++marks[k];
      clear();
    };
    text.onfocus = text.onblur = () => {
      if (k === "p")
        visible("pdrop", !fields.p && !text.value && !text.matches(":focus"));
    };
    box.addEventListener("paste", (e) => {
      const f = e.clipboardData.files[0];
      if (f) {
        e.preventDefault();
        useFile(k, f);
      }
    });
    box.ondragover = (e) => {
      e.preventDefault();
      if (!busy) box.classList.add("hover");
    };
    box.ondragleave = (e) => {
      if (!box.contains(e.relatedTarget)) box.classList.remove("hover");
    };
    box.ondrop = (e) => {
      e.preventDefault();
      box.classList.remove("hover");
      if (!busy && e.dataTransfer.files.length)
        useFile(k, e.dataTransfer.files[0]);
    };
  }
  document.addEventListener("paste", (e) => {
    if (e.defaultPrevented || !e.clipboardData.files.length) return;
    e.preventDefault();
    useFile("p", e.clipboardData.files[0]);
  });
  for (const name of ["dragover", "drop"])
    window.addEventListener(name, (e) => e.preventDefault());
  el("help").onclick = () => el("how").showModal();
  el("close").onclick = () => el("how").close();
  el("pedit").onclick = () => {
    clear();
    el("ptext").focus();
  };
  el("clear").onclick = () => {
    for (const k of panels) {
      el(k + "text").value = "";
      remove(k);
    }
    for (const ref of refs) URL.revokeObjectURL(ref);
    refs.clear();
    el("ptext").focus();
  };
  function draw(cells, canvas, cols) {
    const w = 32,
      rows = Math.ceil(cells.length / cols);
    canvas.width = 12 + Math.min(cells.length, cols) * w;
    canvas.height = 12 + rows * w;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    let tmp = document.createElement("canvas");
    cells.forEach((g, i) => {
      tmp.width = g.w;
      tmp.height = g.h;
      tmp
        .getContext("2d")
        .putImageData(
          new ImageData(
            new Uint8ClampedArray(
              g.data.buffer,
              g.data.byteOffset,
              g.data.length,
            ),
            g.w,
            g.h,
          ),
          0,
          0,
        );
      const s = Math.min(w / g.w, w / g.h);
      ctx.drawImage(
        tmp,
        6 + (i % cols) * w + (w - s * g.w) / 2,
        6 + Math.floor(i / cols) * w + (w - s * g.h) / 2,
        s * g.w,
        s * g.h,
      );
    });
    clearCanvas(tmp);
  }
  function present(out) {
    last = out;
    el("reply").dataset.readout = JSON.stringify({
      left: out.left,
      right: out.right,
      bank: out.bank,
      views: out.views,
      ms: out.ms,
      glyphs: out.cells.length,
      unknown: out.objects,
      posterior: out.posterior,
      cuts: out.cuts,
    });
    visible("empty", false);
    visible("error", false);
    visible("reply", true);
    visible("evidence", true);
    const quoted = out.bank === null;
    const title = quoted ? "Page quote" : "Learned reply";
    put("kind", title);
    draw(out.cells, el("glyphs"), 12);
    put("answer", printable(out.text));
    put(
      "location",
      quoted
        ? "Glyphs " +
            (out.left + 1) +
            "–" +
            out.right +
            " of " +
            out.passage.count +
            ". Check the highlighted passage."
        : "Selected from eight learned replies. No quoted passage.",
    );
    const missing = out.question.unknown + out.passage.unknown;
    put(
      "elapsed",
      out.ms.toFixed(0) +
        " ms · " +
        out.views +
        (out.views === 1 ? " view" : " views") +
        (missing ? " · " + missing + " unregistered marks" : ""),
    );
    put("codes", out.codes.join(" · "));
    put(
      "post",
      "The model assigned " +
        (100 * out.posterior).toFixed(1) +
        "% of its decision probability to this reply. The number measures its preference and cannot tell you whether it is correct.",
    );
    if (out.passage.rescanned || out.question.rescanned)
      el("post").append(" Unlabelled EQG cuts were read again as a picture.");
    put("question", printable(out.question.text));
    highlight("transcript", out.passage.text, out.left, out.right);
    if (fields.p?.kind === "image") display("p", out.cuts);
    else if (quoted) {
      visible("ptext", false);
      visible("pdrop", false);
      visible("pviewtext", true);
      visible("pedit", !fields.p);
      highlight("pviewtext", out.passage.text, out.left, out.right);
      const m = el("pviewtext").querySelector("mark");
      const panel = el("pviewtext");
      panel.scrollTop =
        m.getBoundingClientRect().top -
        panel.getBoundingClientRect().top -
        panel.clientHeight * 0.3;
    }
    for (const [k, r] of [
      ["p", out.passage],
      ["q", out.question],
    ]) {
      if (fields[k])
        put(
          k + "info",
          r.count +
            " glyphs" +
            (r.lines
              ? " · " + r.lines + (r.lines === 1 ? " line" : " lines")
              : ""),
        );
    }
    if (fields.q) put("qname", printable(out.question.text));
    visible("samples", out.cuts.length > 0);
    if (out.cuts.length) {
      const im = out.stitched
          ? new ImageData(
              out.stitched.data,
              out.stitched.width,
              out.stitched.height,
            )
          : fields.p.image,
        ctx = el("cuts").getContext("2d");
      const w = out.cuts.reduce((v, r) => v + r[2] - r[0] + 2, 0),
        h = Math.max(...out.cuts.map((r) => r[3] - r[1]));
      const f = Math.min(1, 8000 / w, 1000 / h);
      ctx.canvas.width = Math.max(1, Math.ceil(w * f));
      ctx.canvas.height = Math.max(1, Math.ceil(h * f));
      let x = 0;
      const tmp = document.createElement("canvas");
      for (const [l, t, r, b] of out.cuts) {
        tmp.width = r - l;
        tmp.height = b - t;
        tmp.getContext("2d").putImageData(im, -l, -t, l, t, r - l, b - t);
        ctx.drawImage(tmp, x * f, 0, (r - l) * f, (b - t) * f);
        x += r - l + 2;
      }
      clearCanvas(tmp);
    }
    if (innerWidth < 801) el("response").scrollIntoView({ block: "start" });
  }
  function save(blob, name) {
    if (!blob) return;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    refs.add(link.href);
    link.download = name;
    link.click();
    setTimeout(() => {
      URL.revokeObjectURL(link.href);
      refs.delete(link.href);
    }, 3000);
  }
  el("png").onclick = () =>
    el("glyphs").toBlob((blob) => save(blob, "lines-answer.png"));
  el("eqg").onclick = () => save(new Blob([last.visible]), "lines-answer.eqg");
  el("source").onclick = () =>
    save(new Blob([last.source]), "lines-original.eqg");
  el("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText(printable(last.text));
      put("copy", "Copied");
    } catch {
      const r = new Range();
      r.selectNodeContents(el("answer"));
      const s = getSelection();
      s.removeAllRanges();
      s.addRange(r);
      put("copy", "Selected");
    }
    setTimeout(() => put("copy", "Copy text"), 1300);
  };
  function ask() {
    if (!ready || busy || loading) return;
    clear();
    for (const k of panels) {
      if (!fields[k] && !el(k + "text").value.trim()) {
        el(k + "text").focus();
        error(
          k === "p" ? "Add a passage to begin." : "Type or open a question.",
        );
        return;
      }
    }
    busy = true;
    controls();
    const part = (k) =>
      fields[k] || { kind: "text", text: el(k + "text").value };
    put("elapsed", "Starting…");
    reader.postMessage({ op: "read", a: part("p"), b: part("q") });
  }
  el("ask").onclick = ask;
  el("qtext").onkeydown = (e) => {
    if (!e.isComposing && e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      ask();
    }
  };
  function take(id) {
    const content = el(id).textContent.trim();
    el(id).remove();
    return content;
  }
  function unbase(s, n) {
    if (Uint8Array.fromBase64) return Uint8Array.fromBase64(s);
    const dst = new Uint8Array(n ?? Math.floor((s.length * 3) / 4));
    let pos = 0;
    for (let i = 0; i < s.length; i += 262144) {
      let b = atob(s.slice(i, i + 262144));
      for (let j = 0; j < b.length; j++) dst[pos++] = b.charCodeAt(j);
    }
    return dst.subarray(0, pos);
  }
  function problem(msg) {
    ready = false;
    busy = false;
    state("error", "Unavailable");
    controls();
    error(msg + " Open this file in a recent version of Chrome or Firefox.");
  }
  function init() {
    try {
      const code = new Blob([take("worker")], { type: "text/javascript" });
      const address = URL.createObjectURL(code);
      reader = new Worker(address);
      reader.onerror = () => problem("The reading engine stopped.");
      reader.onmessage = (e) => {
        const m = e.data;
        if (m.progress) {
          put(
            "elapsed",
            m.progress === "attention"
              ? "Comparing page and question…"
              : "Reading " + m.progress + " · line " + m.i + " / " + m.n,
          );
          return;
        }
        if (m.ready) {
          URL.revokeObjectURL(address);
          ready = true;
          controls();
          return;
        }
        if (!ready) {
          problem(m.error);
          return;
        }
        busy = false;
        controls();
        if (m.error) {
          error(m.error);
          return;
        }
        try {
          present(m.out);
        } catch (err) {
          clear();
          error(err.message);
        }
      };
      const spec = JSON.parse(take("manifest")),
        wasm = unbase(take("binary"));
      const weights = unbase(take("weights"), spec.weightBytes).buffer;
      reader.postMessage({ op: "init", wasm, spec, weights }, [weights]);
    } catch (err) {
      problem("Could not start the reading engine.");
    }
  }
  clear();
  init();
})();
