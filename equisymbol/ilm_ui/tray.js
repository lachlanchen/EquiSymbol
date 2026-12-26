// A thumbnail is a view. Only the server's addressed originals are sent into the model.
(() => {
  const tray = $("tray"), cells = $("tray-cells"), strip = $("tray-strip");
  let source, view, selected = [], working = false;

  function display() {
    $("tray-count").value = (view.start + 1) + "–" + (view.start + view.cells.length) + " / " + view.count;
    $("tray-n").value = selected.length + " / " + view.limit;
    $("tray-prev").disabled = working || !view.start;
    $("tray-next").disabled = working || view.start + view.step >= view.count;
    $("tray-done").disabled = working;
    $("tray-add").disabled = working || selected.length + view.cells.length > view.limit;
    $("tray-flip").disabled = working || selected.length < 2;
    for (const s of ["empty", "replace", "eqg"]) $("tray-" + s).disabled = working || !selected.length;
    for (const [i, button] of Array.from(cells.children).entries()) {
      button.disabled = working || selected.length === view.limit;
      button.classList.toggle("chosen", selected.some((s) => s.index === view.cells[i].index));
    }
    strip.replaceChildren();
    if (!selected.length) strip.textContent = lang("Choose marks above, in the order to be read.", "按想要的阅读顺序点选上方字形。");
    for (const [j, item] of selected.entries()) {
      const button = tile(item, true);
      button.disabled = working;
      button.onclick = () => {
        selected.splice(j, 1);
        display();
        if (selected.length) strip.children[Math.min(j, selected.length - 1)].focus();
      };
      strip.append(button);
    }
  }

  function tile(item, removing) {
    const number = String(item.index + 1);
    const b = node("button", "cell");
    b.type = "button";
    const description = (removing ? lang("Remove ", "移除 ") : lang("Add ", "添加 ")) + number;
    b.setAttribute("aria-label", description);
    b.title = description + " · " + item.shape.join(" × ") + " px" + (item.box ? " · " + item.box.join(", ") : "");
    const image = node("img");
    image.src = imageURL(item.thumb);
    image.alt = "";
    b.append(image, node("span", "", number));
    return b;
  }

  async function browse(start) {
    const next = await call({op:"browse_cells",source,start});
    if (!ui.source || ui.source.hash !== source) throw Error(lang("Reopen the source.", "请重新打开材料。"));
    view = next;
    $("tray-info").textContent = ui.source.info.positioned
      ? lang("Automatic crops in reading order. A crop can contain part of a word or several letters. The new stream drops the rest of the page.",
             "按阅读顺序排列的自动裁切区域。一个区域可能包含半个字或多个字。选取后不带入原页其余部分。")
      : lang("Each cell is an original mark. Only the previews are resized.", "每格都是原始字形，仅缩放预览。");
    cells.replaceChildren();
    for (const item of view.cells) {
      const b = tile(item, false);
      b.onclick = () => {
        if (working || selected.length >= view.limit) return;
        selected.push(item);
        display();
        strip.scrollLeft = strip.scrollWidth;
      };
      cells.append(b);
    }
    cells.scrollTop = 0;
    display();
  }

  async function locked(fn) {
    if (working) return;
    working = true;
    $("tray-alert").textContent = "";
    display();
    try { await fn(); }
    catch (err) { $("tray-alert").textContent = err.message; }
    finally {
      working = false;
      if (tray.open) display();
    }
  }

  $("open-tray").onclick = () => run(async () => {
    selected = [];
    source = ui.source.hash;
    $("tray-alert").textContent = "";
    await browse(0);
    tray.showModal();
  });
  $("tray-prev").onclick = () => locked(() => browse(Math.max(0,view.start-view.step)));
  $("tray-next").onclick = () => locked(() => browse(view.start+view.step));
  $("tray-done").onclick = () => tray.close();
  tray.oncancel = (e) => { if (working) e.preventDefault(); };
  tray.onclose = () => {
    selected = [];
    cells.replaceChildren();
    strip.replaceChildren();
  };
  $("tray-add").onclick = () => {
    selected.push(...view.cells);
    display();
    strip.scrollLeft = strip.scrollWidth;
  };
  $("tray-empty").onclick = () => { selected = []; display(); };
  $("tray-flip").onclick = () => { selected.reverse(); display(); };
  const collect = async () => (await call({op:"assemble",source,indices:selected.map((x)=>x.index)})).input;
  $("tray-eqg").onclick = () => locked(async () => {
    const packet = await collect();
    const a = node("a");
    const url = URL.createObjectURL(new Blob([bytes(packet.value)], {type:"application/octet-stream"}));
    a.href=url;
    a.download="selection.eqg";
    a.click();
    setTimeout(()=>URL.revokeObjectURL(url),5000);
  });
  $("tray-replace").onclick = () => locked(async () => {
    const packet = await collect();
    await put(packet);
    ui.arm = "original";
    $("sight").checked = true;
    mode("ask");
    say("");
    tray.close();
    $("query").focus();
  });
})();
