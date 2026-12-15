(async () => {
  "use strict";
  const $ = (id) => document.getElementById(id),
    url = new URL(location.href),
    arg = url.searchParams;
  const fresh = new Blob(["<!doctype html>\n", document.documentElement.outerHTML], {
    type: "text/html;charset=utf-8",
  });
  const zh = arg.get("lang") === "zh" || (!arg.has("lang") && /^zh/.test(navigator.language));
  const t = (en, cn) => (zh ? cn : en);
  function error(e) {
    const box = $("notice");
    box.hidden = false;
    box.textContent = t(
      String(e.message || e),
      e.message?.includes("Too many distinct")
        ? "测得的不同字形超过 26 个。请使用同一字体的一小段文字。"
        : e.message?.includes("lowercase")
          ? "请输入小写英文字母 a 到 z。"
          : e.name === "SyntaxError"
            ? "请输入用逗号或空格隔开的数字编码。"
            : String(e.message || e),
    );
    for (const tag of [
      "original",
      "local",
      "joint",
      "jointText",
      "localText",
      "summary",
      "ranks",
      "why",
      "ids",
      "pos",
      "size",
    ])
      $(tag).replaceChildren();
    for (const tag of ["raw", "aligned", "support"]) $(tag).disabled = true;
  }
  function save(blob, name) {
    const uri = URL.createObjectURL(blob),
      a = document.createElement("a");
    a.href = uri;
    a.download = name;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(uri), 30000);
  }
  $("save").onclick = () => save(fresh, "EquiSymbol-Type.html");
  if (zh) {
    document.documentElement.lang = "zh-CN";
    document.title = "同一字体的字母 · EquiSymbol";
    document.querySelectorAll("[data-zh]").forEach((el) => {
      el.textContent = el.dataset.zh;
    });
    $("lang").textContent = "English";
  }
  try {
    const net = await TypeSpace.open();
    const tabs = Array.from(document.querySelectorAll(".tabs button"));
    const amount = $("amount"),
      face = $("style"),
      key = $("key"),
      raw = $("image"),
      alt = $("extras");
    const defaultGuide = $("guide").textContent;
    const extraInfo = t(
      "Only the selected pictures enter the comparison. A photo may yield incomplete cuts.",
      "只使用选定图片中的字形。自动切分可能切断字母。",
    );
    let kind = "text",
      intake = null,
      examples = [],
      sample = [],
      read = null,
      selected = -1,
      inputKind = "text";
    const pending = new Map();
    const pres = [
      ["glyphs", "mono"],
      ["analysis", "italic"],
      ["alphabet", "serif"],
    ];
    face.value = net.names.includes(arg.get("style")) ? arg.get("style") : "mono";
    key.value = arg.get("key") || "glyphs";
    amount.value = arg.get("extra") ?? 26;
    function ids() {
      const s = key.value
        .trim()
        .replace(/^\[|\]$/g, "")
        .trim();
      if (!/^\d+(?:[,\s]+\d+)*$/.test(s))
        throw new SyntaxError(
          t("Separate integer IDs by spaces or commas.", "数字编码之间用逗号或空格分隔。"),
        );
      return s.split(/[,\s]+/).map(Number);
    }
    function highlight() {
      if (!read) return;
      const i = selected;
      for (const el of document.querySelectorAll(".strip button"))
        el.setAttribute("aria-pressed", String(+el.dataset.at === i));
      const guesses = read.scores[i],
        direct = read.local.letters[i],
        joint = read.joint.letters[i];
      $("pos").textContent =
        t("Picture " + (i + 1), "第 " + (i + 1) + " 个字形") +
        (direct ? "　" + direct + " → " + joint : "");
      $("ranks").replaceChildren();
      if (!direct) {
        $("why").textContent = t(
          "This cell has no measured ink. Its original pixels are retained.",
          "该位置没有可测的笔画，保留原图。",
        );
        return;
      }
      const pick = guesses.findIndex((z) => z.letter === joint);
      const tie = read.gap === 0;
      $("why").textContent =
        (direct === joint
          ? t(
              "Both readings agree. Higher scores favour a shape. These values are not probabilities.",
              "两次选择相同。形状分数越高，越接近原型。这些数值不是概率。",
            )
          : t(
              "The shape alone ranks “" +
                joint +
                "” at " +
                (pick + 1) +
                ". Choosing it gives the best score for the whole set.",
              "单个字形里，" + joint + " 排第 " + (pick + 1) + "。选择它能让整组总分最高。",
            )) + (tie ? t(" Another assignment tied.", " 还有相同总分的组合。") : "");
      const best = guesses.slice(0, 3);
      if (pick > 2) best[2] = guesses[pick];
      const top = Math.max(0.0001, best[0].score),
        low = Math.min(0, best.at(-1).score);
      for (const c of best) {
        const r = document.createElement("div"),
          letter = document.createElement("b"),
          bar = document.createElement("i"),
          v = document.createElement("em"),
          s = document.createElement("span");
        letter.textContent = c.letter;
        s.textContent = c.score.toFixed(3);
        v.style.width = Math.max(0.02, (c.score - low) / (top - low)) * 100 + "%";
        bar.append(v);
        r.append(letter, bar, s);
        if (c.letter === joint) r.classList.add("won");
        $("ranks").append(r);
      }
    }
    function strip(id, cells) {
      const box = $(id),
        frag = document.createDocumentFragment();
      box.style.setProperty("--count", cells.length);
      box.style.setProperty("--gap", 6 * (cells.length - 1) + "px");
      box.style.setProperty("--smallgap", 4 * (cells.length - 1) + "px");
      for (const [j, c] of cells.entries()) {
        const button = document.createElement("button");
        button.dataset.at = String(j);
        button.setAttribute("aria-label", t("Inspect picture ", "查看第 ") + (j + 1) + t("", " 个字形"));
        if (id !== "original" && read.changed.includes(j)) button.dataset.changed = "";
        const canvas = PocketInput.canvas(c);
        button.append(canvas);
        button.onclick = () => {
          selected = j;
          highlight();
        };
        frag.append(button);
      }
      box.replaceChildren(frag);
    }
    const display = (a) => a.letters.map((k) => k ?? "·").join("");
    function refresh(reset = false) {
      $("notice").hidden = true;
      if (reset) selected = -1;
      try {
        const other = kind === "image" ? examples : net.collection(face.value);
        const size = other.length;
        const amountWanted = +amount.value;
        amount.max = size;
        if (kind !== "image" && reset && amountWanted === 0 && amount.disabled) amount.value = size;
        amount.disabled = !size;
        const n = +amount.value;
        sample = other.slice(0, n);
        $("n").textContent = n + " / " + size;
        $("guide").textContent = kind === "image" ? extraInfo : defaultGuide;
        const gallery = $("grid");
        gallery.replaceChildren();
        for (const [j, c] of other.entries()) {
          const span = document.createElement("span");
          if (j >= n) span.className = "off";
          // Show the reference pictures at a readable size. The model and file
          // exports receive the untouched cells, including their white space.
          const matrix =
            c.width === 72 && c.height === 72 && kind !== "image"
              ? PocketFrame.crop(c, 19, 19, 34, 37)
              : c;
          span.append(PocketInput.canvas(matrix));
          gallery.append(span);
        }
        if (kind === "image" && !intake)
          throw Error(
            t(
              "Open a narrow picture of small printed letters or an exported frame.",
              "请选择一行小写英文字母图片或先前导出的字形帧。",
            ),
          );
        const input =
          kind === "image"
            ? intake.cells
            : kind === "text"
              ? net.text(key.value, face.value)
              : net.tokens(ids(), face.value);
        read = net.read(input, sample);
        if (selected < 0 || selected >= input.length) selected = read.changed[0] ?? 0;
        for (const tag of ["original", "local", "joint"])
          strip(tag, tag === "original" ? read.input : read[tag].cells);
        $("size").textContent =
          (kind === "image" ? intake.route + " · " : "") + input.length + t(" pictures", " 格");
        for (const name of ["local", "joint"]) $(name + "Text").textContent = display(read[name]);
        $("summary").textContent = t(
          read.distinct + " distinct shapes · " + read.changed.length + " changed",
          read.distinct + " 种字形　·　" + read.changed.length + " 处改变",
        );
        $("ids").textContent =
          t("One at a time ", "逐字　") +
          JSON.stringify(read.local.ids) +
          "   /   " +
          t("Together ", "联合　") +
          JSON.stringify(read.joint.ids);
        $("support").disabled = !sample.length;
        $("raw").disabled = $("aligned").disabled = false;
        highlight();
      } catch (e) {
        read = null;
        error(e);
      }
    }
    function setKind(next) {
      if (kind !== next) {
        if (next === "tokens" && inputKind !== "tokens") {
          try {
            key.value = net.encode(/^[a-z]{1,256}$/.test(key.value) ? key.value : "glyphs").join(" ");
          } catch (_) {
            key.value = "";
          }
        }
        if (next === "text" && inputKind === "tokens") {
          try {
            key.value = net.decode(ids());
          } catch (_) {
            key.value = "glyphs";
          }
        }
        if (next !== "image") {
          inputKind = next;
          amount.max = 26;
          amount.value = 26;
        } else {
          amount.max = examples.length;
          amount.value = examples.length;
        }
      }
      kind = next;
      for (const btn of tabs) {
        btn.classList.toggle("on", btn.dataset.kind === kind);
        btn.setAttribute("aria-pressed", String(btn.dataset.kind === kind));
      }
      $("typed").hidden = kind === "image";
      $("upload").hidden = kind !== "image";
      $("label").textContent =
        kind === "tokens" ? t("Native token IDs", "原生编码序列") : t("Lowercase a–z", "小写英文字母");
      refresh(true);
    }

    for (const btn of tabs) btn.onclick = () => setKind(btn.dataset.kind);
    for (const [i, id] of ["a", "b", "c"].entries())
      $(id).onclick = () => {
        const [s, style] = pres[i];
        face.value = style;
        key.value = kind === "tokens" ? net.encode(s).join(" ") : s;
        amount.value = 26;
        refresh(true);
      };
    for (const id of ["raw", "aligned", "support"])
      $(id).onclick = async () => {
        try {
          if (!read) return;
          save(
            await net.frame(id === "raw" ? read.input : id === "aligned" ? read.joint.cells : sample),
            "EquiSymbol-" + id + ".png",
          );
        } catch (e) {
          error(e);
        }
      };
    let syncing = false;
    for (const name of ["original", "local", "joint"])
      $(name).onscroll = (e) => {
        if (syncing) return;
        syncing = true;
        for (const id of ["original", "local", "joint"])
          if (name !== id) $(id).scrollLeft = e.target.scrollLeft;
        requestAnimationFrame(() => (syncing = false));
      };
    key.oninput = () => refresh(true);
    face.onchange = () => refresh(true);
    amount.oninput = () => refresh(false);
    for (const target of [raw, alt]) {
      target.onchange = async () => {
        const f = target.files[0],
          token = {};
        pending.set(target, token);
        if (target === alt) examples = [];
        else intake = null;
        refresh(true);
        if (!f) return;
        try {
          const next = await net.image(f);
          if (token !== pending.get(target) || kind !== "image") return;
          if (target === alt) {
            examples = next.cells;
            amount.max = examples.length;
            amount.value = examples.length;
          } else intake = next;
          refresh(true);
        } catch (e) {
          if (token === pending.get(target) && kind === "image") error(e);
        }
      };
    }
    $("clear").onclick = () => {
      pending.delete(alt);
      alt.value = "";
      examples = [];
      refresh(true);
    };
    $("lang").onclick = () => {
      const freshUrl = new URL(location.href);
      freshUrl.searchParams.set("lang", t("zh", "en"));
      location.replace(freshUrl.href);
    };
    setKind("text");
    document.documentElement.dataset.loaded = "1";
  } catch (e) {
    error(e);
    document.documentElement.dataset.loaded = "failed";
  }
})();
