const $=id=>document.getElementById(id);
const element=(tag,text)=>{const node=document.createElement(tag); node.textContent=text; return node;};
let worker, picture=null, url="", messages=[], busy=false, last=null;

const readingCheckpoint = new URLSearchParams(location.search).get("checkpoint") === "reading";
if (readingCheckpoint) {
  document.querySelector("h1").textContent = "视觉对话 · 阅读实验版";
  document.querySelector(".intro").textContent = "粘贴一段原文，再问一个能从文中回答的问题。本页使用第 265,386 步的实验权重，在你的浏览器中生成回答。";
}

function status(s) { $("status").textContent=s; }
function attachment(file) {
  if (url) URL.revokeObjectURL(url);
  picture=file; url=file?URL.createObjectURL(file):"";
  if (file) $("preview").src=url;
  else { $("preview").removeAttribute("src"); $("picture").value=""; }
  $("attachment").hidden=!file;
}
function controls(active) {
  busy=active;
  for (const id of ["question","send","clear","limit"]) $(id).disabled=active;
  $("picture").disabled=active || messages.length>0;
  $("remove").disabled=active || messages.length>0;
  $("stop").hidden=!active; $("send").hidden=active;
}
function turn(title,text) {
  const section=element("article","");section.className="turn";
  const p=element("p",text);
  section.append(element("h2",title),p); $("thread").append(section);return {section,p};
}
function addInk(section,result) {
  if (!result.ink.length) return;
  const detail=element("details",""), label=element("summary","查看模型预测的字形");
  const canvas=element("canvas","");
  const across=Math.min(24,result.ink.length);
  canvas.width=across*16; canvas.height=Math.ceil(result.ink.length/across)*8;
  canvas.style.width=Math.min(canvas.width*3,650)+"px";
  const ctx=canvas.getContext("2d"), image=ctx.createImageData(canvas.width,canvas.height);
  image.data.fill(255);
  result.ink.forEach((tile,i)=>{
    for(let y=0;y<8;y++) for(let x=0;x<16;x++) {
      const j=4*((Math.floor(i/across)*8+y)*canvas.width+(i%across)*16+x);
      image.data[j]=image.data[j+1]=image.data[j+2]=tile[y*16+x];
    }
  });
  ctx.putImageData(image,0,0); detail.append(label,canvas); section.append(detail);
}
function fail(msg) {
  if (last) last.section.remove();
  const user=messages.pop();
  if (user) { $("question").value=user.content; $("thread").lastElementChild?.remove(); }
  last=null; controls(false); status(msg);
}
function getWorker() {
  if (worker) return worker;
  const workerUrl = new URL("./worker.mjs", import.meta.url);
  if (readingCheckpoint) workerUrl.searchParams.set("checkpoint", "reading");
  worker = new Worker(workerUrl, {type:"module"});
  worker.onerror=e=>{worker?.terminate();worker=null;fail(e.message||"计算失败，请检查网络和浏览器。");};
  worker.onmessage=({data})=>{
    if (data.kind==="loading") status("正在加载并校验模型权重…");
    else if (data.kind==="running") status("正在本机推理 · "+data.step.toLocaleString()+" 步");
    else if (data.kind==="token") last.p.textContent=data.text;
    else if (data.kind==="error") fail(data.message);
    else if (data.kind==="done") {
      const r=data.result; last.p.textContent=r.text;
      const meta=element("p",data.step.toLocaleString()+" 步 · "+r.ids.length+" 词元 · "+
        (r.stop==="eos"?"自然结束":"达到长度上限")+" · "+(data.ms/1000).toFixed(2)+" 秒");
      meta.className="meta";meta.title=data.weights;last.section.append(meta);addInk(last.section,r);
      messages.push({role:"assistant",content:r.text});last=null;controls(false); status("就绪");
    }
  };
  return worker;
}
$("picture").onchange=e=>{const f=e.target.files[0]; if(f && f.size>12e6) {status("请选择小于 12 MB 的图片");return;} attachment(f||null);};
$("remove").onclick=()=>attachment(null);
$("clear").onclick=()=>{messages=[]; $("thread").replaceChildren();$("question").value=""; attachment(null);controls(false);status("就绪");};
$("stop").onclick=()=>{worker?.terminate();worker=null;fail("已停止。本次问题可以重新发送。");};
$("composer").onsubmit=e=>{
  e.preventDefault();const text=$("question").value.trim(); if(!text||busy)return;
  const user=turn("你",text);
  if (picture && messages.length===0) {const img=element("img","");img.src=url;img.alt="输入图片";user.section.append(img);}
  messages.push({role:"user",content:text});last=turn("EquiSymbol Native","");
  $("question").value=""; controls(true);
  getWorker().postMessage({messages,file:picture,limit:Number($("limit").value)});
};
const transferred=sessionStorage.getItem("equisymbol-native-page");
if (transferred) {
  sessionStorage.removeItem("equisymbol-native-page");
  if (transferred.startsWith("data:image/png;base64,")) {
    const blob=await (await fetch(transferred)).blob();
    attachment(new File([blob],"source-page.png",{type:"image/png"}));
  }
}
