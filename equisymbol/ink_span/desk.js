"use strict";
const el=id=>document.getElementById(id);
const choose=(zh,en)=>english?en:zh;
let english=new URLSearchParams(location.search).get("lang")==="en";
const translations={
  tag:"Local reading desk",title:"An answer in the original ink.",
  subtitle:"Ask about a Chinese passage. The model selects a piece of the page. Check the highlighted source, especially if it contains no answer.",
  source:"Passage",example:"Another passage",file:"Image, glyphs or text",askFile:"Image or file",type:"Type instead",
  question:"Question",other:"Another question",answer:"Printed answer",empty:"The original marks will appear here.",
  selection:"Back on the page",cuts:"Show cuts",how:"How it reads",read:"Read page",style:"Square print",whole:"This picture includes 資料, 問題 and 回答 headings",
  explain:"Typed material becomes a printed page. The scanner finds glyph centres and the reader selects two endpoints. Download the EQG stream to reuse the returned marks as another input.",
  privacy:"Runs on this computer. No reading history is stored.",limits:"Horizontal print works best. Small type, columns and handwriting can confuse the reader."
};
const examples=[
  ["市图书馆周一闭馆。周二至周五，阅览室上午九点开放，下午六点关闭。周六和周日，阅览室上午十点开放，下午四点关闭。","阅览室周末下午几点关闭？","市图书馆哪天闭馆？"],
  ["陈老师上午带学生到植物园观察银杏树，下午带他们去自然博物馆看恐龙化石。回校后，大家在教室里整理了照片。","下午，陈老师带学生去了哪里？","学生们在哪里整理照片？"],
  ["研究小组在成都采集了第一批样本。两年后，他们在昆明采集了第二批样本。所有样本都送到武汉的实验室保存。","第二批样本采自哪里？","所有样本都送到哪个城市保存？"],
  ["茶館開在碼頭旁，書店開在郵局對面。李先生每天下午到茶館聽故事，晚上回書店整理舊書。","書店開在哪裡？","李先生下午到茶館做什麼？"]
];
let selected=0,question=1,application=null,replay=null,revision=0,cuts=false;
let attachments={source:null,ask:null};
const menus=Array.from(document.querySelectorAll("[data-key]")).map(x=>[x,x.textContent]);
const files=[];
function caption(){
  if(application){
    const n=(application.coefficients/1e6).toFixed(1);
    el("model").textContent=choose("本机","Local")+"  ·  "+n+"M"+(application.experimental?choose("  ·  实验","  ·  Study"):"");
  }
  if(replay){
    const r=replay,span=r.span;
    el("line").textContent=span?choose("原文第 "+(span[0]+1)+" 至 "+span[1]+" 格   ·   "+r.passage.length+" 个检测位置",
      "Passage marks "+(span[0]+1)+"–"+span[1]+" of "+r.passage.length):"";
    el("switch").textContent=cuts?choose("查看原页","Hide cuts"):choose("查看分格","Show cuts");
  }
}
function language(){
  document.documentElement.lang=choose("zh-Hans","en");
  el("lang").textContent=choose("English","中文");
  for(const [node,zh] of menus)node.textContent=choose(zh,translations[node.dataset.key]);
  caption();
}
function invalidate(){
  revision++;replay=null;
  for(const url of files) URL.revokeObjectURL(url);
  files.length=0;
  el("paperBlock").hidden=true;
  el("answer").hidden=true;
  el("placeholder").hidden=false;
  el("downloads").replaceChildren();
  el("status").textContent=el("clock").textContent="";
}
function reset(name){
  attachments[name]=null;
  el(name==="source"?"passage":"ask").hidden=false;
  el(name+"Preview").replaceChildren();
  el(name+"Preview").hidden=el(name+"Reset").hidden=true;
  el(name+"File").value="";
  if(name==="source"){
    el("formMode").hidden=true;
    el("whole").checked=false;
    el("askArea").hidden=false;
  }
  invalidate();
}
function fill(replace){
  if(replace) {
    reset("source");
    el("passage").value=examples[selected][0];
    el("another").hidden=false;
    question=1;
  }
  reset("ask");
  el("ask").value=examples[selected][question];
}
function preview(name,text,url) {
  const node=el(name+"Preview");
  node.replaceChildren();
  if(url){
    const image=new Image();
    image.alt=text;
    image.src=url;
    node.appendChild(image);
  }
  node.append(document.createTextNode(text));
  el(name==="source"?"passage":"ask").hidden=true;
  node.hidden=el(name+"Reset").hidden=false;
  if(name==="source")el("formMode").hidden=!url;
}
function asData(file){
  return new Promise((ok,no)=>{
    const reader=new FileReader();
    reader.onload=()=>ok(reader.result);
    reader.onerror=()=>no(Error("Read error"));
    reader.readAsDataURL(file);
  });
}
async function attach(name,file){
  if(!file)return;
  reset(name);
  if(name==="source")el("another").hidden=true;
  try{
    if(file.size>8*1024*1024||!file.size)throw Error("Size");
    const ext=file.name.toLowerCase().split(".").pop();
    if(ext==="txt"){
      el(name==="source"?"passage":"ask").value=await file.text();
      return;
    }
    if(ext==="json"){
      const value=JSON.parse(await file.text());
      if(!Array.isArray(value)||!value.length||!value.every(Number.isInteger))throw Error("IDs");
      attachments[name]={kind:"tokens",value};
      preview(name,file.name,null);
      return;
    }
    if(ext!=="eqg"&&!["image/png","image/jpeg","image/webp"].includes(file.type))throw Error("Image");
    const data=await asData(file);
    attachments[name]={kind:ext==="eqg"?"glyphs":"photo",value:data.split(",")[1]};
    preview(name,file.name,ext==="eqg"?null:data);
  }catch(e){el("status").textContent=choose("请使用 8 MiB 以内的照片、文字、EQG 或数字数组。","Use images, text, EQG or a content ID array under 8 MiB.");}
}
function paint() {
  if(!replay)return;
  const r=replay;
  const layer=el("paper"),ctx=layer.getContext("2d");
  layer.width=r.sheet.width;
  layer.height=r.sheet.height;
  ctx.drawImage(r.sheet,0,0);
  if(cuts) {
    ctx.strokeStyle="#00695590";
    for(const [x,y,z,t] of r.passage)ctx.strokeRect(x+.5,y+.5,z-x-1,t-y-1);
  }
  caption();
}
function array(data){
  const chars=atob(data);
  return Uint8Array.from(chars,c=>c.charCodeAt(0));
}
function url(data,type){
  const x=URL.createObjectURL(new Blob([array(data)],{type}));
  files.push(x);
  return x;
}
function bytes(data){return JSON.parse(new TextDecoder().decode(array(data)));}
async function present(rec,version) {
  if(version!==revision)return;
  const out=rec.outputs;
  const r=bytes(out["positions.json"]);
  el("clock").textContent=rec.ms.toFixed(1)+" ms";
  if(!r.span){
    el("status").textContent=rec.status==="question_limit"?choose("问题超过 128 个位置，请缩短。","Please shorten the question to 128 marks."):choose("未找到完整的原文和问题，请检查版面。","The reader could not locate both passage and question.");
    return;
  }
  const sheet=new Image(),answer=el("answer");
  sheet.src=url(out["selection.png"],"image/png");
  answer.src=url(out["answer.png"],"image/png");
  await Promise.all([sheet.decode(),answer.decode()]);
  if(version!==revision)return;
  answer.width=Math.min(1024,answer.naturalWidth*2);
  el("placeholder").hidden=true;
  answer.hidden=false;
  replay={...r,sheet};
  el("paperBlock").hidden=false;
  cuts=false;
  paint();
  const a=r.passage[r.span[0]];
  el("paper").parentNode.scrollTop=Math.max(0,a[1]*el("paper").clientWidth/sheet.width-58);
  for(const [key,type] of [["answer.eqg","application/octet-stream"],["answer.png","image/png"],["selection.png","image/png"],["positions.json","application/json"]]){
    const link=document.createElement("a");
    link.href=url(out[key],type);link.download=key;link.textContent="↓ "+key;
    el("downloads").append(link);
  }
  el("status").textContent="";
  if(innerWidth<801)el("out").scrollIntoView({block:"nearest"});
}
function part(id,field) {
  const item=attachments[id]||{kind:"text",value:el(field).value};
  if(item.kind==="text"&&!item.value.trim())throw Error(choose("请输入原文和问题。","Enter both passage and question."));
  return {...item,fixed:el("fixed").checked};
}
async function run(){
  invalidate();
  const v=revision;
  el("run").disabled=true;
  try{
    const payload={passage:part("source","passage"),ask:el("whole").checked?null:part("ask","ask")};
    el("status").textContent=choose("正在阅读…","Reading…");
    const reply=await fetch("/read",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
    const data=await reply.json();
    if(!reply.ok)throw Error(data.error||"Error");
    await present(data,v);
  }catch(e){
    if(v===revision)el("status").textContent=e.message;
  }finally{el("run").disabled=false;}
}
for(const name of ["source","ask"]){
  const file=el(name+"File");
  el(name+"Reset").onclick=()=>reset(name);
  file.onchange=()=>attach(name,file.files[0]);
  const area=el(name+"Zone");
  area.ondragover=e=>{e.preventDefault();area.classList.add("drag")};
  area.ondragleave=()=>area.classList.remove("drag");
  area.ondrop=e=>{e.preventDefault();area.classList.remove("drag");attach(name,e.dataTransfer.files[0])};
  area.onpaste=e=>{if(e.clipboardData.files.length){e.preventDefault();attach(name,e.clipboardData.files[0]);}};
}
el("whole").onchange=()=>{invalidate();el("askArea").hidden=el("whole").checked};
el("switch").onclick=()=>{cuts=!cuts;paint();};
el("lang").onclick=()=>{english=!english;language();};
el("run").onclick=run;
el("example").onclick=()=>{selected=(selected+1)%examples.length;fill(true);};
el("another").onclick=()=>{question=3-question;fill(false);};
for(const id of ["ask","fixed"])el(id).oninput=invalidate;
el("passage").oninput=()=>{invalidate();el("another").hidden=true};
document.onkeydown=e=>{if((e.ctrlKey||e.metaKey)&&e.key==="Enter"&&!el("run").disabled)run()};
language();fill(true);
fetch("/model").then(r=>r.json()).then(data=>{application=data;caption()}).catch(()=>{el("model").textContent=choose("请重新启动本机服务","Restart local reader");});
