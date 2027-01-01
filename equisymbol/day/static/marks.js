// Pixel concordance. A repeated pattern can have several readings.
const marks = (() => {
  const root = make("div");
  root.id = "repeat";
  const count = make("span");
  count.setAttribute("aria-live", "polite");
  const go = make("button");
  go.id = "next-shape";
  root.append(count, go);
  el("probe").after(root);
  const choose = make("button", "", "sample");
  choose.id = "just-read";
  el("example").before(choose);
  const open = make("button", "", "sample");
  open.id = "ask-now";
  el("submit").after(open);
  let goal = null;
  const start = () => {
    if (flight) return;
    el("model").value = "unified";
    el("model").onchange();
    questionBox.focus();
  };
  open.onclick = start;
  choose.onclick = () => {
    if (flight || !d) return;
    el("model").value = "transcribe";
    el("model").onchange();
    if (page.pending()) return warn("renderFirst");
    if (page.data().data.trim()) submit();
    else page.focus();
  };
  const ask = () => {
    if (model() === "transcribe") {
      el("model").value = "unified";
      controls();
    }
  };
  function sync(ready,running) {
    const alone = ready && model()==="transcribe";
    el("ask-label").parentElement.hidden = el("askbox").hidden = !!alone;
    choose.hidden = !ready || ["transcribe","history","across"].includes(model());
    choose.textContent = L("Read only", "只读字形");
    choose.disabled = running;
    open.hidden = !alone;
    open.disabled = running;
    open.textContent = L("Ask about this page", "就这段原文提问");
    if (!alone) return;
    for (const key of ["try","next","example"]) el(key).hidden = true;
    if (!running) el("submit").querySelector("span").textContent = L("Read into glyphs","读成字形流");
    el("waiting").querySelector("h3").textContent = L("See each mark", "逐个查看字形");
    el("waiting").querySelector("p").textContent = L(
      "Type words, choose a page or reopen a glyph stream. You can ask a question later.",
      "输入文字，选择页面，或重读字形流。读完再提问也可以。"
    );
  }
  function clear() {
    root.hidden=true;
    goal=null;
  }
  function description(r) {
    if (!r.camera_used) return L(
      "Read from the supplied marks. No new cuts were made.",
      "沿用已有的字形边界，没有重新切分。"
    );
    const n = r.inserted.length;
    return L(
      "The model cut this page into marks and inserted " + n + " spaces. Check the shapes against the page.",
      "模型已将本页切为字形，插入 " + n + " 个空格。请和原图逐一核对。"
    );
  }
  function highlight(ctx,view) {
    clear();
    const all=answer.same_shape, key=all?.[activePlane]?.[pointer];
    if (!key || anchor!==null) return;
    let n=0, local=0, first=null, next=null, here=false;
    const fields=Array.from(el("plane").options,x=>x.value);
    ctx.save();
    ctx.strokeStyle="#8c5413";
    ctx.setLineDash([ctx.lineWidth*1.9,ctx.lineWidth*1.6]);
    for (const field of fields) {
      const ids=all[field]||[];
      for (let i=0;i<ids.length;i++) {
        if (ids[i]!==key) continue;
        if (field===activePlane && i===pointer) {
          here=true;
          continue;
        }
        n++;
        if (!first) first=[field,i];
        if (here && !next) next=[field,i];
        if (field===activePlane) {
          const [x,y,r,b]=view.boxes[i];
          ctx.strokeRect(x,y,r-x,b-y);
          local++;
        }
      }
    }
    ctx.restore();
    root.hidden=false;
    if (!n) {
      go.hidden=true;
      count.textContent=L("No identical shape in the other marks.", "其余字形中没有完全相同的图样。");
      return;
    }
    const choice=next||first;
    goal={record:answer,choice};
    count.textContent=L(
      "Same pixels elsewhere · " + n + " (" + local + " in this view)",
      "图样相同的其他位置 · "+n+" 处（当前视图 "+ local+" 处）"
    );
    go.hidden=false;
    go.textContent=L("Next · ", "下一个 · ")+displayName(choice[0])+" "+(choice[1]+1);
  }
  go.onclick=async()=>{
    if (flight || !goal || goal.record!==answer) return;
    const {record,choice:[key,i]}=goal;
    if (activePlane!==key) {
      clear();
      el("plane").value=key;
      const v=paint+1;
      await display(key);
      if (answer!==record || activePlane!==key || paint!==v) return;
    }
    inspect(i,true);
  };
  clear();
  function pair(r,key) {
    if (!globalThis.crypto?.subtle || !["image","paired"].includes(r.input)) return null;
    if (key !== "page" && key !== "answer") return null;
    const {page,answer} = r.strips;
    if (page.marks !== answer.marks) return null;
    const fields = [page,answer].map(x => bytes(r.blobs[x.packet]));
    return fields[0].length + fields[1].length + 48 <= 16777216 ? fields : null;
  }
  return {sync,clear,ask,description,inspect:highlight,pair};
})();
