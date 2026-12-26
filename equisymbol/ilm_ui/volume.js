
// The book is chosen locally at launch. The browser sends only a question.
const lookupButton = node("button", "lookup", "");
lookupButton.id = "lookup";
lookupButton.type = "button";
$("send").before(lookupButton);
let pageHit = null;

function bookSize(documentInfo) {
  const count = documentInfo.pages.toLocaleString("en-US");
  lookupButton.dataset.en = "Search " + count + (count === "1" ? " page" : " pages") + " & ask";
  lookupButton.dataset.zh = "检索 " + count + " 页并作答";
  lookupButton.textContent = lang(lookupButton.dataset.en, lookupButton.dataset.zh);
}

lookupButton.onclick = () => run(async () => {
  const text = $("query").value;
  if (!text.trim() && !ui.question)
    throw Error(lang("Ask a question about the open book.", "请先输入一个关于这本书的问题。"));
  const body = { op: "find" };
  if (ui.question) {
    if (text.trim()) body.caption = text;
  } else body.input = {kind: "text", value: text};
  say(lang("Looking for a page…", "查找相关的页面…"));
  const d = await call(body);
  showPage(d.view);
  if (ui.arm === "observe" || ui.mode !== "ask") ui.arm = "ink";
  mode("ask");
  $("sight").checked = true;
  $("follow").checked = false;
  pageHit = {meta: d.search, page: d.view.preview, question: d.question_ink};
  try {
    await submit();
  } finally {
    pageHit = null;
  }
});

function attachSearch(out, data) {
  const current = pageHit;
  if (!current) return;
  const meta = current.meta;
  data.trace.search = meta;
  const label = meta.source + "  ·  " + meta.selected + "/" + meta.documents;
  const button = node("button", "matches", label + "  ·  " +
    lang("Show patch matches", "查看匹配区域") + (meta.tie ? lang(" (tie)", "（并列）") : ""));
  button.type = "button";
  button.onclick = () => inspectMatches(current);
  out.append(button);
}

async function inspectMatches(current) {
  const dialog = node("dialog", "registration");
  const meta = current.meta;
  const head = node("header", "");
  const close = node("button", "", lang("Close", "关闭"));
  close.type = "button";
  close.onclick = () => dialog.close();
  head.append(node("strong","",meta.source), close);
  const tip = node("p", "", lang(
    "Move along the question. Each square is paired with its best match on this page. The matches select a page and can miss the answer.",
    "在问题上移动，每个小格都对应页面上得分最高的区域。匹配用于选页，可能找不到答案。"));
  const row = node("div","matchControls");
  const slider = node("input","");
  slider.type = "range";
  slider.min = "0";
  slider.max = String(meta.matches.length - 1);
  slider.value = "0";
  slider.setAttribute("aria-label", lang("Question patch", "问题区域"));
  const at = node("output","");
  row.append(slider,at);
  const body = node("div","matchPaper");
  const surfaces = await Promise.all(["question", "page"].map(async (key) => {
    const image = new Image();
    image.src = imageURL(current[key]);
    await image.decode();
    const source = key === "page" ? meta.entry : meta.question;
    const canvas = node("canvas", key);
    canvas.setAttribute("aria-label",key === "page" ? lang("Selected page","选中页") : lang("Question","问题"));
    const scale = Math.min(2, 1600 / Math.max(image.width,image.height));
    canvas.width = Math.max(1, Math.round(image.width * scale));
    canvas.height = Math.max(1, Math.round(image.height * scale));
    const g = canvas.getContext("2d");
    function draw(i) {
      const [left,top,right,bottom] = meta.matches[i][key];
      const [x,y] = [canvas.width/source.size[0],canvas.height/source.size[1]];
      g.drawImage(image,0,0,canvas.width,canvas.height);
      g.fillStyle = "rgba(238,120,25,.24)";
      g.fillRect(x*left,y*top,x*(right-left),y*(bottom-top));
      g.strokeStyle = "#bd3718";
      g.lineWidth = Math.max(2,canvas.width/470);
      g.strokeRect(x*left,y*top,x*(right-left),y*(bottom-top));
    }
    return {canvas,draw};
  }));
  function update(i) {
    slider.value = String(i);
    at.textContent = (i+1) + " / " + meta.matches.length;
    surfaces.forEach((item) => item.draw(i));
  }
  const question = surfaces[0].canvas;
  question.onpointermove = question.onpointerdown = (e) => {
    const b = question.getBoundingClientRect();
    const [h,w] = meta.question.grid;
    function bound(r,n) { return Math.max(0,Math.min(n - 1,Math.floor(n*r))); }
    update(w * bound((e.clientY-b.top)/b.height,h) + bound((e.clientX-b.left)/b.width,w));
  };
  slider.oninput = () => update(Number(slider.value));
  update(0);
  body.append(surfaces[1].canvas);
  const scores = node("p","scores",lang("Leading pages", "前五页") + "  ·  " +
    meta.order.slice(0,5).map((n) => n + " (" + (meta.scores[n-1]/meta.scale).toFixed(4) + ")").join("    "));
  dialog.append(head, tip, question, row, body, scores);
  dialog.addEventListener("close", () => dialog.remove(), {once:true});
  document.body.append(dialog);
  dialog.showModal();
}
