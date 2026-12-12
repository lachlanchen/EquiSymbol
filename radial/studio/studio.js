"use strict";

const $ = id => document.getElementById(id);
const all = sel => Array.from(document.querySelectorAll(sel));
let zh = navigator.language.startsWith("zh"), card, pending, input, view, photo, reply, page;
let revision = 0, edit = false, codes = false, generating = false, reading = false;
const t = (en,cn) => zh ? cn : en;
const num = n => n.toLocaleString(zh ? "zh-CN" : "en-US");
const txt = (id,v="") => { $(id).textContent = v; };
const visible = (id,show) => { $(id).hidden = !show; };
const dialogue = () => card?.mode === "dialogue";
let exchanges=[];
const historyTurns = () => exchanges.flat();
const currentSigns = () => view?.signs || (view?.sign ? [view.sign] : []);
const pngSrc = sheet => "data:image/png;base64,"+sheet.png;
function node(name,value="",style=""){
  const n = document.createElement(name);
  n.textContent = value;
  if(style) n.className=style;
  return n;
}
function message(body=""){
  visible("notice",body);
  txt("notice",body);
}
const fail = ex => message(ex.message || String(ex));
function action(id,fn) {
  $(id).onclick = () => Promise.resolve().then(fn).catch(fail);
}
function tab(id) {
  all("button[data-tab]").forEach(btn=>{
    const active = btn.dataset.tab === id;
    visible(btn.dataset.tab,active);
    if(active) btn.setAttribute("aria-current","page");
    else btn.removeAttribute("aria-current");
  });
  if (id==="training") refresh();
  if (id==="work") draw();
}
all("button[data-tab]").forEach(btn=>{ btn.onclick=()=>tab(btn.dataset.tab); });
action("clock",()=>tab("training"));
function labels() {
  document.documentElement.lang = zh ? "zh" : "en";
  all("[data-zh]").forEach(el=>{
    el.dataset.en ??= el.textContent;
    el.textContent=t(el.dataset.en,el.dataset.zh);
  });
  txt("lang",t("中文","English"));
  $("prompt").placeholder=t("Type here, paste an image or drop a page.","输入文字，或粘贴、拖入图片");
  $("question").placeholder=t("Optional question about this input","也可针对上方资料提问");
  $("head").placeholder=t("Enter a character, word or affix","输入汉字、单词或词缀");
  const chat = dialogue();
  txt("heading",chat ? t("Ask the model","与模型对话") : t("Read and continue","阅读与续写"));
  txt("answerHeading",chat ? t("Response","回答") : t("Continuation","续写"));
  txt("note",chat ? t("A small experimental language model. Check important details against the original sources.",
                       "这是实验性小模型。重要信息请核对原始资料。") :
    t("This checkpoint continues a document. It can repeat or invent details. Try a line in English or Chinese.",
      "此检查点学习的是续写，中英文均可。输出可能重复或失实。"));
  txt("placeholder",t("Waiting for input","等待输入"));
  txt("placeholderHelp",t("The model reads pictures and typed text through the same symbol stream.",
                          "模型会将图像和文字转换为同一种符号流。"));
  txt("connection",card ? t("Local model","本地模型") : t("Connecting","连接中"));
  if (card) {
    txt("modelLabel",t("LOCAL","本地")+"  /  "+(card.language/1e6).toFixed(1)+"M  /  "+
        t("STEP ","步数 ")+num(card.step));
    txt("modelId","SHA-256  "+card.fingerprint.slice(0,12));
    $("modelId").title=card.fingerprint;
    txt("scoreNote",t("Step, ID, probability, percent and copy contribution. Scores precede sampling and UTF-8 filtering.",
       "依次为步数、编号、概率条、概率和复制贡献。概率取自采样与 UTF-8 过滤之前。"));
    if (page !== undefined) sources($("records"),page);
    training(card.training);
  }
  controls();
  display();
  showHistory();
  if (reply) showReply();
}
action("lang",()=>{zh=!zh;labels();});
function controls() {
  const ready = view && view.text.trim() && !reading && !generating && card && !edit;
  $("run").disabled=!ready;
  txt("runTitle",generating ? t("Generating…","生成中…") :
      reading ? t("Reading…","识别中…") : dialogue()?t("Send","发送"):t("Continue","续写"));
  for(const id of ["openFile","clear","prompt","editor","question","openPacket","file","packetFile",
    "sample","seed","limit","wire","newChat"]) $(id).disabled=generating;
  for(const id of ["inputIds","inputGlyphs","inputPacket"]) $(id).disabled=!ready;
  $("save").disabled=generating || !reply;
  visible("inputGrid",card?.tiles);
  $("inputGrid").disabled=!ready;
  $("outputGrid").disabled=!reply?.sheet || generating;
  visible("follow",dialogue());
  for(const id of ["again","copy","outputPacket"]) $(id).disabled=generating || !reply?.stream.text;
  $("follow").disabled=!reply || generating || !reply.stream.text;
  $("mode").disabled=!view || edit || generating;
  $("edit").disabled=!view || generating;
  all("[data-prefix]").forEach(x=>{x.disabled=generating;});
  txt("mode",codes?t("View text","查看文字"):t("View codes","查看编码"));
  txt("edit",edit?t("Apply","应用"):t("Edit","编辑"));
  visible("ask",dialogue());
  visible("editor",edit);
  visible("reading",!edit);
}
function display() {
  $("reading").classList.toggle("muted",!view?.text);
  $("reading").dataset.format=codes ? "symbols" : "text";
  txt("reading",view?.text ? (codes ? view.ids.join(" ") : view.text) :
    reading ? t("Reading the input…","识别中…") :
    view ? t("No readable glyphs","未识别到清晰字形") :
           t("Text and codes will appear here.","文字与编码会显示在这里。"));
  txt("stats",view?num(view.codepoints.length)+t(view.codepoints.length===1?" character · ":" characters · "," 字符 · ")+num(view.ids.length)+t(view.ids.length===1?" symbol":" symbols"," 符号"):"");
  const dir=view?.orientation;
  let source = "";
  if (view?.source==="tiles") source=t("Exact grid","原始字格");
  else if (currentSigns().length) source=num(currentSigns().length)+t(currentSigns().length===1?" sign":" signs"," 字形");
  else if(view?.rows.length) source = num(view.rows.length)+t(view.rows.length===1?" region":" regions"," 区域")+
    (dir.vertical?t(" · vertical"," · 竖排"):"")+(dir.turns?" · "+dir.turns*90+"°":"");
  else if (view?.corrected_bits) source = view.corrected_bits.reduce((a,b)=>a+b,0)+t(" bits repaired"," 位已纠正");
  else if(view) source = input.stream?t("Imported","已导入"):t("Typed","文字");
  txt("observation",source);
  const signs=currentSigns();
  visible("signs",signs.length);
  $("signRows").replaceChildren();
  const stage={oracle:t("Oracle bone","甲骨文"),bronze:t("Bronze","金文"),
    spring_autumn:t("Spring and Autumn","春秋"),warring_states:t("Warring States","战国"),
    seal:t("Seal script","篆书"),clerical:t("Clerical script","隶书"),liushutong:t("Liushutong","六书通")};
  for(const item of signs) {
    const line=node("div","","sign");
    line.append(node("span",stage[item.category]||item.category));
    for(const [i,c] of item.candidates.entries()) {
      const label=node("span",c,"glyphItem");
      label.append(node("small",(item.near[i]*100).toFixed(1)+"%"));
      line.append(label);
    }
    $("signRows").append(line);
  }
  draw();
}
function draw(){
  if (!photo || !$("preview").clientWidth || !$("observed").naturalWidth) return;
  const img=$("observed"), canvas=$("overlay"), ctx=canvas.getContext("2d");
  const turns=view?.orientation.turns||0;
  const w=turns%2 ? img.naturalHeight : img.naturalWidth;
  const h=turns%2 ? img.naturalWidth : img.naturalHeight;
  canvas.width=canvas.clientWidth*devicePixelRatio;
  canvas.height=canvas.clientHeight*devicePixelRatio;
  const s=Math.min((canvas.width-4)/w,(canvas.height-4)/h);
  ctx.translate(canvas.width/2,canvas.height/2);
  ctx.scale(s,s); ctx.save();
  ctx.rotate(turns*Math.PI/2+(view?.deskew||0)*Math.PI/180);
  ctx.drawImage(img,-img.naturalWidth/2,-img.naturalHeight/2);
  ctx.restore();
  ctx.translate(-w/2,-h/2);
  ctx.lineWidth=1.4*devicePixelRatio/s;
  ctx.strokeStyle="#267157c7";
  ctx.fillStyle="#60ad8f16";
  const symbols=currentSigns();
  for (const row of (symbols.length ? symbols : view?.rows||[])) {
    const [x,y,r,b]=row.box;
    ctx.fillRect(x,y,r-x,b-y);
    ctx.strokeRect(x,y,r-x,b-y);
  }
}
new ResizeObserver(draw).observe($("preview"));
async function post(path,value,stream=false) {
  const resp=await fetch("/api/"+path,{method:"POST",headers:{"Content-Type":"application/json"},
                                      body:JSON.stringify(value)});
  if (stream && resp.ok) return resp.body;
  const record=await resp.json();
  if(!resp.ok) throw new Error(record.error);
  return record;
}
function resetAnswer() {
  reply=null;
  visible("noText",false);
  $("replyPng").removeAttribute("src");
  txt("evidenceText");$("evidence").open=false;
  visible("evidence",false);visible("glyphBand",false);
  for (const id of ["replySource","answer","trace"]) visible(id,false);
  for (const id of ["answer","state","speed","steps","replySource"]) txt(id);
  visible("empty",true);
  $("trace").open=false;
}
function reset(value,blob=null,keepQuestion=false) {
  revision++;
  clearTimeout(pending);
  input=value; edit=false; reading=!!value; view=null;
  if(photo) URL.revokeObjectURL(photo);
  photo = blob ? URL.createObjectURL(blob) : null;
  $("signs").open=false;
  if(photo) $("observed").src=photo;
  else $("observed").removeAttribute("src");
  visible("preview",photo);
  visible("prompt",!photo);
  if(value?.text===undefined) $("prompt").value="";
  if(!keepQuestion) $("question").value="";
  resetAnswer(); message(); controls(); display();
  return revision;
}
// Serialize inspections. A result from a previous keystroke must never
// replace the text shown for a subsequent document.
let inspected = Promise.resolve();
async function inspect(value,serial){
  if(serial!==revision) return;
  try {
    const result=await post("read",value);
    if(serial!==revision) return;
    view=result.stream;
    if(value.stream) $("prompt").value=view.text;
  } catch(ex) {
    if (serial===revision) fail(ex);
  } finally {
    if(serial===revision){ reading=false;controls();display(); }
  }
}
function queue(value,serial) {
  inspected=inspected.then(()=>inspect(value,serial));
  return inspected;
}
function type() {
  const s=$("prompt").value, value=s ? {text:s}:null;
  const serial=reset(value,null,true);
  if(value) pending=setTimeout(()=>queue(value,serial),170);
}
$("prompt").oninput=type;
$("question").oninput=()=>{resetAnswer();controls();};
$("observed").onload=draw;
action("openFile",()=>$("file").click());
action("openPacket",()=>$("packetFile").click());
action("clear",()=>{reset(null);$("prompt").focus();});
action("mode",()=>{codes=!codes;controls();display();});
action("edit",async ()=>{
  if (!edit) {
    edit=true;
    $("editor").value=codes ? view.ids.join(" ") : view.text;
    controls(); $("editor").focus();
  } else {
    const v=$("editor").value;
    if(codes && !/^\s*\d+([,\s]+\d+)*\s*$/.test(v))
      throw new Error(t("Enter whole IDs separated by spaces.","请用空格分隔整数编号。"));
    const value=codes ? {stream:{alphabet:view.alphabet,ids:v.trim().split(/[,\s]+/).map(Number)}} : {text:v};
    $("prompt").value=codes ? "" : v;
    await queue(value,reset(value,null,true));
  }
});
async function image(blob){
  if (!blob || generating) return;
  if (blob.size>14*1024*1024) throw new Error(t("Use an image under 14 MiB.","图片不能超过 14 MiB。"));
  const serial=reset({image:""},blob);
  const url=await new Promise((resolve,reject)=>{
    const fr=new FileReader();
    fr.onerror=()=>reject(fr.error); fr.onload=()=>resolve(fr.result);
    fr.readAsDataURL(blob);
  });
  if (serial!==revision || generating) return;
  input.image=url.slice(url.indexOf(",")+1);
  await queue(input,serial);
}
for(const button of all("[data-prefix]")) {
  button.onclick=async()=>{
    try {
      const change=reset(null);
      reading=true; controls(); display();
      const file=await fetch("/prefix/"+button.dataset.prefix);
      if(!file.ok) throw new Error("Missing input image");
      const data=await file.blob();
      if (change===revision) await image(data);
    } catch(ex) {reading=false; controls(); display(); fail(ex);}
  };
}
$("file").onchange=e=>{ image(e.target.files[0]).catch(fail); e.target.value=""; };
$("packetFile").onchange=async e=>{
  const f=e.target.files[0]; e.target.value="";
  if(!f) return;
  try {
    if (f.size>20*1024*1024) throw new Error("Stream too large");
    const before=revision;
    const stream=JSON.parse(await f.text()), value={stream};
    if (generating || revision!==before) return;
    await queue(value,reset(value));
  } catch(ex) {fail(ex);}
};
$("drop").ondragover=e=>{e.preventDefault();$("drop").classList.add("over");};
$("drop").ondragleave=()=>$("drop").classList.remove("over");
$("drop").ondrop=e=>{
  e.preventDefault(); $("drop").classList.remove("over");
  image(e.dataTransfer.files[0]).catch(fail);
};
document.addEventListener("paste",e=>{
  if($("work").hidden || generating || $("grid").open) return;
  const blob=Array.from(e.clipboardData.files).find(f=>f.type.startsWith("image/"));
  if (blob) {e.preventDefault();image(blob).catch(fail);}
});
document.addEventListener("keydown",e=>{
  if($("grid").open || e.isComposing) return;
  if(e.key==="Escape" && edit){ edit=false; controls(); display(); }
  if ((e.ctrlKey || e.metaKey) && e.key==="Enter" && !$("work").hidden && !$("run").disabled)
    $("run").click();
});
document.addEventListener("click",e=>{
  if(!$("settings").contains(e.target)) $("settings").open=false;
});

function download(name,data) {
  const a=node("a");
  a.download="equisymbol-"+name+".json";
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:"application/json"}));
  document.body.appendChild(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(a.href),30000);
}
const transport = v=>({alphabet:v.alphabet,ids:v.ids});
action("inputIds",()=>download("input",transport(view)));
action("inputGlyphs",()=>download("glyphs",{alphabet:view.alphabet,codepoints:view.codepoints}));
for (const id of ["inputPacket","outputPacket"]) action(id,async()=>{
  const v=id==="inputPacket"?view:reply.stream;
  download(id,await post("symbols",{stream:transport(v)}));
});
action("save",()=>download("result",{input:view,question:$("question").value,history:historyTurns(),output:reply}));
function showHistory(){
  visible("thread",exchanges.length);
  txt("threadLabel",num(exchanges.length)+t(exchanges.length===1?" previous exchange":" previous exchanges"," 轮历史对话"));
  const root=$("turns");root.replaceChildren();
  for (const {role,text} of historyTurns()) {
    const part=node("div");
    part.append(node("strong",role==="assistant"?"EquiSymbol":role==="image"?t("Document","资料"):t("You","你")),
      node("div",text));
    root.append(part);
  }
}
action("follow",()=>{
  const body=reply.excerpt?.text ?? view.text;
  const q=$("question").value;
  const messages=q.trim()?[{role:"image",text:body},{role:"user",text:q}]:[{role:"user",text:body}];
  messages.push({role:"assistant",text:reply.stream.text});
  let dropped=reply.dropped;
  while(dropped>0 && exchanges.length) dropped-=exchanges.shift().length;
  exchanges.push(messages);
  while(historyTurns().length>32) exchanges.shift();
  reset(null);showHistory();$("prompt").focus();
});
action("newChat",()=>{exchanges=[];reset(null);showHistory();$("prompt").focus();});
action("again",()=>{
  const value={stream:transport(reply.stream)};
  return queue(value,reset(value));
});
action("copy",async()=>{
  await navigator.clipboard.writeText(reply.emission.text);
  txt("copy",t("Copied","已复制"));
  setTimeout(()=>txt("copy",t("Copy","复制")),1400);
});

function sources(root,item) {
  root.replaceChildren();
  if(!item) {
    root.append(node("p",t("No matching entry in this collection.","该资料库中没有匹配的条目。"),"muted"));
    return;
  }
  const block=node("article","","sourcecard"), heading=node("div","","sourceTitle");
  heading.append(node("strong",item.head),node("span",item.sections.length+t(item.sections.length===1?" source record":" source records"," 条记录"),"muted"));
  block.append(heading);
  if(item.images?.length){
    const strip=node("div","","history");
    for(const p of item.images) {
      const box=node("figure"), tile=node("img"), label=node("figcaption",p.stage);
      tile.src="data:image/png;base64,"+p.png;
      tile.alt=item.head+" · "+p.stage;
      tile.title=p.source+" · "+(Array.isArray(p.link)?p.link.join(" / "):p.link)+" · "+p.sha;
      label.append(node("br"),p.source);
      const use=node("button",t("Read image","识别字形"),"quiet");
      use.type="button";
      use.onclick=async()=>{
        if(generating || $("grid").open) return;
        // Type and label stay in this viewer. Only opaque image bytes enter the camera.
        const blob=new Blob([Uint8Array.from(atob(p.png),v=>v.charCodeAt(0))],{type:"image/png"});
        tab("work");await image(blob).catch(fail);
        $("work").scrollIntoView({block:"start"});
      };
      box.append(tile,label,use); strip.append(box);
    }
    block.append(strip);
  }
  for(const [idx,record] of item.sections.entries()) {
    const group=node("section","","record"), title=node("div"), fields=node("div");
    const here=record.location;
    const location=typeof here==="string"?here:JSON.stringify(here);
    title.append(node("h3","["+(idx+1)+"] "+record.title),
      node("small",[record.source,record.id,location].filter(Boolean).join(" · ")));
    if(record.abridged) title.append(node("p",t("Excerpt","节选"),"muted"));
    for(const [k,v] of Object.entries(record.facts)) {
      fields.append(node("h4",k),node("div",v,"fact"));
    }
    group.append(title,fields); block.append(group);
  }
  root.append(block);
}
let query=0;
$("lookup").onsubmit=async e=>{
  e.preventDefault();
  const id=++query; page=undefined;
  txt("records",t("Opening the local index…","正在查询本地索引…"));
  try {
    const result=await post("reference",{head:$("head").value.trim()});
    if(query===id){page=result; sources($("records"),result);}
  } catch(ex) {if(query===id)txt("records",ex.message);}
};
for (const example of all("[data-head]")) example.onclick=()=>{
  $("head").value=example.dataset.head; $("lookup").requestSubmit();
};

function showReply() {
  const {emission:y,received,seen,seconds,reference}=reply;
  visible("empty",false); visible("answer",!!y.text); visible("noText",!y.text); txt("answer",y.text);
  const stop=({eos:t("Natural stop","正常结束"),cap:t("Limit reached","达到上限")})[y.stop]||y.stop;
  const amount=y.trace.length;
  txt("state",stop+" · "+num(amount)+t(" steps"," 步"));
  txt("speed",seconds.toFixed(2)+" s · "+(amount/seconds).toFixed(1)+t(" steps/s"," 步/秒"));
  const notices=[];
  if(seen<received) notices.push(t("The model used ","模型使用了 ")+num(seen)+" / "+num(received)+t(" input symbols."," 个输入符号。"));
  if(reply.dropped) notices.push(num(reply.dropped)+t(" earlier messages were outside the context."," 条早期消息超出上下文。"));
  if(!y.valid_utf8) notices.push(t("Raw bytes include invalid UTF-8. The display uses replacement characters.","原始字节包含无效 UTF-8，已用替换字符显示。"));
  if(notices.length) message(notices.join(" "));
  visible("glyphBand",reply.sheet && reply.sheet.length);
  if(reply.sheet) $("replyPng").src=pngSrc(reply.sheet);
  const x=reply.excerpt;
  if(x) {
    visible("evidence",true);
    txt("evidenceLabel",(x.method==="recent"?t("End of input","输入末尾"):t("Selected passage","选中段落"))+" · "+num(x.start+1)+"–"+num(x.stop));
    txt("evidenceText",x.text);
  }
  if(reference){
    const el=$("replySource");el.replaceChildren();visible("replySource",true);
    const detail=node("details");
    detail.append(node("summary",t("Model requested a source · ","模型查阅资料 · ")+reference.head));
    const info=node("div"); sources(info,reference.page); detail.append(info);
    el.append(detail);
  }
  const list=$("steps");list.replaceChildren();
  for (const [i,step] of y.trace.entries()) {
    const row=node("div","","traceitem"), bar=node("progress"), p=Math.exp(step.logp);
    bar.max=1;bar.value=p;
    const copy=card.address?(step.copy_share*100).toFixed(1)+"%":"—";
    row.title="log p = "+step.logp+" · argmax "+step.unconstrained+
      (card.address?" · source index "+step.address+" · gate "+step.gate:"");
    row.append(node("span",i+1),node("span",step.token),bar,node("span",(100*p).toFixed(1)+"%"),node("span",copy));
    list.append(row);
  }
  visible("trace",amount);
}
function line(item) {
  if(item.event==="error") throw new Error(item.error);
  if(item.event==="reading") txt("state",t("Generating a source request…","正在生成查阅请求…"));
  if(item.event==="symbol"){
    txt("answer",item.text);
    $("answer").scrollTop=$("answer").scrollHeight;
  }
  if(item.event==="reply") {
    if(item.model!==card.fingerprint || item.bundle!==card.bundle) throw new Error(t("Checkpoint changed. Reload the page.","检查点已更新，请刷新页面。"));
    reply=item;showReply();
  }
}
action("run",async()=>{
  generating=true;document.body.dataset.phase="generating";resetAnswer();message();controls();
  $("settings").open=false;
  visible("empty",false);visible("answer",true);txt("state",t("Generating…","生成中…"));
  try {
    const request={input,limit:Number($("limit").value),temperature:Number($("sample").value),seed:Number($("seed").value)};
    request.wire=$("wire").value==="utf8";
    request.bundle=card.bundle;
    if(dialogue()) {
      request.history=historyTurns();
      if($("question").value.trim()) request.question=$("question").value;
    }
    const stream=await post("run",request,true);
    const reader=stream.getReader(), decoder=new TextDecoder();
    let partial="";
    for(;;) {
      const {value,done}=await reader.read();
      partial+=decoder.decode(value,{stream:!done});
      const lines=partial.split("\n");
      partial=lines.pop();
      for(const s of lines) if(s) line(JSON.parse(s));
      if(done) break;
    }
    if(!reply) throw new Error(t("The generation was interrupted.","生成中断。"));
  } catch(ex) {
    txt("state",t("Stopped","已停止"));
    throw ex;
  } finally {
    generating=false; delete document.body.dataset.phase;controls();
  }
});

function training(data){
  const root=$("trainingData"), meter=$("meter");
  root.replaceChildren();visible("plot",false);visible("meter",data);
  if(!data) {
    root.append(node("p",t("No local training record available.","本地没有训练记录。")));
    return;
  }
  const {step,total,tokens,rate,evaluation,devices,complete,updated}=data;
  meter.value=step/total; meter.title=num(step)+" / "+num(total);
  txt("clock",t("Pretraining · ","预训练 · ")+(100*step/total).toFixed(1)+"%");
  const stats=node("div","","stats");
  for(const [k,v] of [
    [t("Updates","训练步数"),num(step)],
    [t("Symbols seen","训练符号数"),(tokens/1e9).toFixed(3)+"B"],
    [t("Symbols per second","每秒符号数"),num(Math.round(rate))],
    [t("Development loss","开发集损失"),evaluation.at(-1)?.loss.toFixed(4)??"–"]
  ]) {
    const tile=node("div");tile.append(node("span",k,"muted"),node("strong",v));stats.append(tile);
  }
  const stamp=new Date(updated*1000).toLocaleString(zh?"zh-CN":"en-GB");
  const details=[devices+" GPU",num(data.documents)+t(" documents"," 文档"),
    num(data.sources.length)+t(" corpora"," 语料库"),complete?t("Complete","已完成"):t("Saved at ","保存于 ")+stamp];
  root.append(stats,node("p",details.join("  ·  "),"muted"));
  if(evaluation.length<2) return;
  const plot=$("curve");plot.replaceChildren();visible("plot",true);
  const min=Math.floor(Math.min(...evaluation.map(x=>x.loss))*10)/10;
  const max=Math.ceil(Math.max(...evaluation.map(x=>x.loss))*10)/10+0.01;
  const last=evaluation.at(-1);
  function svg(name,properties,label=""){
    const el=document.createElementNS("http://www.w3.org/2000/svg",name);
    for (const [k,v] of Object.entries(properties)) el.setAttribute(k,v);
    el.textContent=label;
    plot.append(el);
  }
  const xs=x=>63+914*x/last.step, ys=y=>220-202*(y-min)/(max-min);
  for(let j=0;j<=4;j++){
    const n=Math.round(last.step*j/4),v=min+j*(max-min)/4;
    svg("line",{x1:63,x2:977,y1:ys(v),y2:ys(v),class:"grid"});
    svg("text",{x:5,y:ys(v)+5},v.toFixed(2));
    svg("text",{x:xs(n),y:247,"text-anchor":"middle"},num(n));
  }
  svg("polyline",{points:evaluation.map(x=>xs(x.step)+","+ys(x.loss)).join(" "),fill:"none"});
  for(const e of evaluation) svg("circle",{cx:xs(e.step),cy:ys(e.loss),r:3.3,class:"point"});
  txt("legend",t("Training update","训练步数")+"  ·  "+num(last.step)+
    t(" measured of "," / ")+num(total)+t(" scheduled"," 预定"));
}
async function refresh(){
  try {
    const res=await fetch("/api/model");
    if(!res.ok) throw new Error("Local service unavailable");
    const status=await res.json();
    if(card && status.bundle!==card.bundle) {
      message(t("The model has changed. Reload to use it.","模型已更换，请刷新页面。"));
      return;
    }
    const first=!card;card=status;
    if(first) labels();
    else training(card.training);
    document.body.dataset.connected="true";txt("connection",t("Local model","本地模型"));
  } catch(ex) {
    delete document.body.dataset.connected;txt("connection",t("Offline","未连接"));
    if(!card)fail(ex);
  }
}
labels(); refresh();
setInterval(()=>{if(!document.hidden)refresh();},45000);
