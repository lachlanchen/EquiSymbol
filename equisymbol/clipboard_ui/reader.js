"use strict";
const by = (k) => document.getElementById(k);
const strings = {
  title:["Ask a page","读一页，问一句"], offline:["Starting…","启动中…"], ready:["Local reader","本机阅读"], cpu:["CPU reader","本机 CPU"],
  reset:["Clear both","清空"], page:["Page","原页"], question:["Question","问题"], open:["Choose file","选择文件"],
  remove:["Remove","移除"], edit:["Edit","编辑"], reply:["Answer","回答"], read:["Read page","阅读回答"],
  empty:["The answer will appear here. Each question starts a new reading.","回答将在这里显示。每次提问均独立读页。"],
  ask:["Ask one short question about the page.","针对这一页提一个简短的问题。"],
  passage:["Paste a passage or screenshot here, or drop a page.","在这里粘贴文字、截图，或拖入文件。"],
  formats:["Text, image, EQG, EQW or ID list","文字、图片、EQG、EQW 或编号列表"],
  record:["Reading record","下载记录"], view:["Page as read","阅读时的页面"], marked:["Quoted marks in amber","黄色标记为引用位置"],
  zoom:["Enlarge","放大"], close:["Close","关闭"], local:["Read on this computer","在这台电脑上运行"],
  help:["Answers can be wrong. Compare them with the page before using them.","回答可能出错，请与原页核对。"],
  general:["Generated from the picture. Check the wording on the page. No source location was inferred.","依据图像生成，未定位原文。请核对原页。"],
  quote:["Compare the quoted marks with the suggested spelling.","请核对原字形与识读结果。"],
  bank:["The reader chose a short learned answer. No passage was selected.","模型选择了学到的短答，未选取原文。"],
  limit:["The reader reached the length limit. This answer may be incomplete.","模型达到了长度限制，回答可能不完整。"],
  rejected:["The reader could not use this input. Try a shorter passage or a clearer picture.","模型无法读取。请缩短文字或使用更清晰的图片。"],
  unknown:["No exact spelling","无法确定编码"], missing:["No visible answer","没有可见回答"],
  size:["Use one file up to 16 MiB per field.","每栏可使用一个不超过 16 MiB 的文件。"],
  input:["Check both fields. Use a short passage, one question, and supported still images or glyph files.","请检查输入。请使用短文、单个问题，以及支持的静态图片或字形文件。"],
  busy:["Reading the page…","正在阅读…"], failure:["The reader could not finish. Check the local service and try again.","阅读未完成。请检查本机服务后重试。"],
  source:["Source marks","原字形"], answer:["Proposed marks","回答字形"], signs:["Save glyphs","保存字形"], count:["characters","字符"],
  paused:["The local reader is closed. Start it again to continue.","本机阅读服务已关闭，请重新启动。"],
  context:["Model time","模型耗时"]
};
let lang = navigator.language.toLowerCase().startsWith("zh")?1:0;
let mode="offline", msg="",busy=false, response=null, revision=0;
const words=k=>strings[k][lang];
const fields=["page","question"];
const attached={page:null,question:null}, tickets={page:0,question:0}, pending=new Set();
const urls=[];
function showMsg(key) {
  msg=key;by("notice").hidden=!key;
  by("notice").textContent=key?words(key):"";
  by("notice").className=key==="busy"?"busy":"";
}
function ready(){
  for(const k of fields) {
    by(k+"-size").textContent=attached[k]?"":(by(k).value.length?Array.from(by(k).value).length+" "+words("count"):"");
  }
  by("send").disabled=busy||mode==="offline"||mode==="paused"||pending.size!==0||fields.some(k=>!attached[k]&&!by(k).value.trim());
}
function translate(){
  document.documentElement.lang=lang?"zh":"en";
  by("language").textContent=lang?"English":"中文";
  by("language").lang=lang?"en":"zh";
  document.querySelectorAll("[data-t]").forEach(el=>el.textContent=words(el.dataset.t));
  document.querySelectorAll("[data-p]").forEach(el=>el.placeholder=words(el.dataset.p));
  by("connection").textContent=words(mode);
  by("connection").className=(mode==="ready"||mode==="cpu")?"live":"";
  if(response)describe();
  ready();showMsg(msg);
}
function release(){
  for (const u of urls.splice(0)) URL.revokeObjectURL(u);
  by("record").removeAttribute("href");
}
function invalidate(){
  revision++;response=null;release();
  by("result").hidden=true;by("empty").hidden=false;
  by("word").textContent=by("engine").textContent=by("basis").textContent=by("elapsed").textContent="";
  by("pictures").replaceChildren();
  by("sheet").hidden=by("page-edit").hidden=true;
  by("viewport").removeAttribute("src");
  by("focus").close();
  by("focus").querySelector("img").removeAttribute("src");
  by("page-box").hidden=false;by("page-size").parentElement.hidden=false;
  if(!busy)showMsg("");ready();
}
function discard(k){
  ++tickets[k];pending.delete(k);
  if(attached[k]?.url) URL.revokeObjectURL(attached[k].url);
  attached[k]=null;
  by(k+"-preview").querySelector("img").removeAttribute("src");
  by(k+"-preview").querySelector("figcaption").textContent="";
  by(k+"-file").value="";
  by(k+"-preview").hidden=by(k+"-remove").hidden=true;
  by(k).hidden=false;by(k).value="";
  invalidate();
}
async function attach(k,file){
  if(!file)return;
  discard(k);
  if(!file.size||file.size>16*1024*1024)return showMsg("size");
  pending.add(k);ready();
  const t=tickets[k];
  try{
    const ext=file.name.toLowerCase().split(".").pop();
    const text=ext==="json"||ext==="txt";
    let data=text?await file.text():await new Promise((ok,no)=>{
      const fr=new FileReader();
      fr.onload=()=>ok(String(fr.result).split(",")[1]);
      fr.onerror=no;fr.readAsDataURL(file);
    });
    if(t!==tickets[k])return;
    const preview=by(k+"-preview");
    const img=preview.querySelector("img");
    const picture=["image/jpeg","image/png","image/webp"].includes(file.type);
    const url=picture?URL.createObjectURL(file):null;
    attached[k]={url,packet:{kind:ext==="json"?"ids":text?"text":"pixels",data}};
    img.hidden=!url;if(url)img.src=url;
    preview.querySelector("figcaption").textContent=file.name;
    by(k).hidden=true;preview.hidden=by(k+"-remove").hidden=false;
    invalidate();
  }catch{if(t===tickets[k])showMsg("input")}
  finally{if(t===tickets[k])pending.delete(k);ready()}
}
function describe(){
  const value=response.reading.reply;
  by("word").textContent=value.text??words(value.answer?"unknown":"missing");
  by("basis").textContent=words(value.stop==="limit"?"limit":value.stop==="rejected"?"rejected":value.engine==="general"?"general":value.span?"quote":"bank");
  by("view-note").textContent=words(value.region.length?"marked":"view");
  by("elapsed").textContent=words("context")+" "+(response.inference_ms<1000?Math.round(response.inference_ms)+" ms":(response.inference_ms/1000).toFixed(2)+" s");
}
function urlOf(blob){const url=URL.createObjectURL(blob);urls.push(url);return url}
function binary(value,mime) {
  const bytes=Uint8Array.from(atob(value),c=>c.charCodeAt(0));
  return urlOf(new Blob([bytes],{type:mime}));
}
function display(result){
  release();
  response=result;
  const data=result.reading.reply, images=result.images;
  by("engine").textContent=data.engine==="native"?"EquiSymbol Lines":"Qwen3-VL-2B";
  by("result").hidden=by("sheet").hidden=by("page-edit").hidden=false;
  by("empty").hidden=by("page-box").hidden=by("page-size").parentElement.hidden=true;
  by("viewport").src=binary(images.page.png,"image/png");
  by("record").href=urlOf(new Blob([JSON.stringify(result.reading,null,2)],{type:"application/json"}));
  by("pictures").replaceChildren();
  for(const key of ["original","answer"]){
    const item=images[key];
    if(!item||(key==="original"&&!data.span))continue;
    const frame=document.createElement("div");frame.className="strip";frame.id="strip-"+key;
    const header=document.createElement("div");header.className="inks";
    const title=document.createElement("strong");title.dataset.t=key==="original"?"source":"answer";title.textContent=words(title.dataset.t);
    header.append(title);
    const img=new Image();img.src=binary(item.png,"image/png");img.alt=title.textContent;
    for(const type of ["png","eqg"]){
      const a=document.createElement("a");
      a.href=type==="png"?img.src:binary(item.eqg,"application/octet-stream");
      a.download=key+"."+type;
      if(type==="eqg"){a.dataset.t="signs";a.textContent=words("signs")}else a.textContent="PNG";
      header.append(a);
    }
    frame.append(header,img);by("pictures").append(frame);
  }
  describe();
  if(matchMedia("(max-width:780px)").matches)by("result").scrollIntoView({block:"nearest"});
}
by("desk").onsubmit=async event=>{
  event.preventDefault();if(by("send").disabled)return;
  invalidate();busy=true;ready();showMsg("busy");
  const t=revision;
  try{
    const input=Object.fromEntries(fields.map(k=>[k,attached[k]?.packet||{kind:"text",data:by(k).value}]));
    const r=await fetch("/reading",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(input)});
    if(t!==revision)return;
    if(!r.ok){showMsg(r.status===400?"input":r.status===413?"size":"failure");return}
    const result=await r.json();
    if(t!==revision)return;
    showMsg("");display(result);
  }catch{if(t===revision)showMsg("failure")}
  finally{busy=false;if(msg==="busy")showMsg("");ready()}
};
for(const k of fields){
  by(k+"-pick").onclick=()=>{const picker=by(k+"-file");picker.value="";picker.click()};
  by(k+"-file").onchange=e=>attach(k,e.target.files[0]);
  by(k+"-remove").onclick=()=>{discard(k);by(k).focus()};
  by(k).oninput=()=>{if(pending.has(k)){tickets[k]++;pending.delete(k)}invalidate()};
  by(k).onkeydown=e=>{if(e.key==="Enter"&&(e.ctrlKey||e.metaKey)){e.preventDefault();by("desk").requestSubmit()}};
  const section=by(k+"-box").closest("section");
  section.ondragover=e=>{e.preventDefault();by(k+"-box").classList.add("over")};
  section.ondragleave=()=>by(k+"-box").classList.remove("over");
  section.ondrop=e=>{e.preventDefault();by(k+"-box").classList.remove("over");attach(k,e.dataTransfer.files[0])};
}
document.addEventListener("paste",e=>{
  const f=e.clipboardData.files[0];if(!f)return;
  e.preventDefault();
  attach(e.target.closest?.(".request")?"question":"page",f);
});
by("reset").onclick=()=>{fields.forEach(discard);by("page").focus()};
by("page-edit").onclick=()=>{by("sheet").hidden=by("page-edit").hidden=true;by("page-box").hidden=by("page-size").parentElement.hidden=false;if(!attached.page)by("page").focus()};
by("language").onclick=()=>{lang=1-lang;translate()};
by("zoom").onclick=by("see").onclick=()=>{by("focus").querySelector("img").src=by("viewport").src;by("focus").showModal()};
by("close").onclick=()=>by("focus").close();
translate();
fetch("/room").then(r=>r.json()).then(x=>{mode=x.about.cpu?"cpu":"ready";translate()}).catch(()=>{mode="paused";translate();showMsg(mode)});
