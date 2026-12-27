"use strict";
const el=k=>document.getElementById(k);
const en=new URL(location.href).searchParams.get("lang")==="en", say=(cn,eng)=>en?eng:cn;
if(en){
 document.documentElement.lang="en";
 document.title="Ask the page · EquiSymbol";
 for(const node of document.querySelectorAll("[data-en]")) node.textContent=node.dataset.en;
 for(const node of document.querySelectorAll("[data-hint]"))node.placeholder=node.dataset.hint;
 el("lang").textContent="中文";el("lang").href="/";el("lang").hreflang="zh";
 el("marks").alt="Selected ink";
 el("drawing").setAttribute("aria-label","Selected span in the passage");
}
const examples=[
  ["市图书馆周一闭馆。周二至周五，阅览室上午九点开放，下午六点关闭。周六和周日，阅览室上午十点开放，下午四点关闭。","阅览室周末下午几点关闭？","市图书馆哪天闭馆？"],
  ["陈老师上午带学生到植物园观察银杏树，下午带他们去自然博物馆看恐龙化石。回校后，大家在教室里整理了照片。","下午，陈老师带学生去了哪里？","学生们在哪里整理照片？"],
  ["研究小组在成都采集了第一批样本。两年后，他们在昆明采集了第二批样本。所有样本都送到武汉的实验室保存。","第二批样本采自哪里？","所有样本都送到哪个城市保存？"],
  ["茶館開在碼頭旁，書店開在郵局對面。李先生每天下午到茶館聽故事，晚上回書店整理舊書。","書店開在哪裡？","李先生下午到茶館做什麼？"]
];

let turn=-1,part=1,version=0,busy=false,released=null;
let selected=null, positions=null, paper=null;
const attached={passage:null,ask:null};
const counters={passage:0,ask:0};
const download=[];
const initial=[el("message").textContent,el("tip").textContent];

function message(title,tip=""){
 el("message").textContent=title;
 el("tip").textContent=tip;
 el("notice").hidden=false;
}
function reset(){
 ++version;
 for(const url of download)URL.revokeObjectURL(url);
 download.length=0;positions=paper=selected=null;
 el("reply").hidden=el("paper").hidden=true;
 el("timing").textContent="";
 message(...initial);
}
function input(key,value=""){
 counters[key]++;
 const data=attached[key];
 if(data?.url)URL.revokeObjectURL(data.url);
 attached[key]=null;
 el(key+"File").replaceChildren();el(key+"File").hidden=true;
 el(key).hidden=false;el(key).value=value;
 el(key==="passage"?"pFile":"qFile").value="";
 el("other").hidden=true;
 if(key==="passage"){el("formOnly").hidden=true;el("combined").checked=false;el("questionBox").hidden=false;}
 reset();
}
function showFile(key,item,name,url=null){
 input(key);
 attached[key]={item,url};
 const holder=el(key+"File");
 if(url){const thumb=new Image();thumb.alt=name;thumb.src=url;holder.append(thumb);}
 const note=document.createElement("span");note.textContent=name;holder.append(note);
 holder.hidden=false;el(key).hidden=true;
 if(key==="passage"&&item.kind==="photo")el("formOnly").hidden=false;
}
function pack(bytes){
 let a="";
 for(let i=0;i<bytes.length;i+=16384)a+=String.fromCharCode(...bytes.subarray(i,i+16384));
 return btoa(a);
}
async function loadFile(key,file){
 if(!file)return;
 const job=++counters[key];
 reset();
 try{
  if(!file.size||file.size>8*1024*1024)throw Error();
  const bytes=new Uint8Array(await file.arrayBuffer());
  if(counters[key]!==job)return;
  let item,url=null;
  if(/\.json$/i.test(file.name)){
   item={kind:"tokens",value:JSON.parse(new TextDecoder().decode(bytes))};
   if(!Array.isArray(item.value)||!item.value.length||!item.value.every(Number.isSafeInteger))throw Error();
  }else if(/\.eqg$/i.test(file.name))item={kind:"glyphs",value:pack(bytes)};
  else{
   if(!/^image\/(png|jpeg|webp)$/.test(file.type))throw Error();
   item={kind:"photo",value:pack(bytes)};url=URL.createObjectURL(file);
  }
  showFile(key,item,file.name,url);
 }catch{
  if(counters[key]===job){input(key);message(say("文件无法打开","Cannot open file"),say("请用 8 MiB 以内的图片、EQG 或数字数组。","Use an image, EQG or array of token IDs up to 8 MiB."));}
 }
}
for(const [key,field,clear] of [["passage","pFile","clearP"],["ask","qFile","clearQ"]]){
 el(field).addEventListener("change",e=>loadFile(key,e.target.files[0]));
 el(clear).onclick=()=>{input(key);el(key).focus()};
 el(key).oninput=()=>{counters[key]++;el("other").hidden=true;reset()};
 el(key).onpaste=e=>{const file=e.clipboardData?.files[0];if(file){e.preventDefault();loadFile(key,file);}};
 el(field).parentNode.onkeydown=e=>{if(e.key===" "||e.key==="Enter"){e.preventDefault();el(field).click()}};
}
el("combined").onchange=()=>{el("questionBox").hidden=el("combined").checked;reset()};
el("example").onclick=()=>{
 turn=(turn+1)%examples.length;
 part=1;
 input("passage",examples[turn][0]);input("ask",examples[turn][part]);el("other").hidden=false;
 el("example").textContent=say("下一个示例","Next example");
};
el("other").onclick=()=>{part=3-part;input("ask",examples[turn][part]);el("other").hidden=false;};
el("repeat").onclick=()=>{if(selected){showFile("passage",{kind:"glyphs",value:selected},say("上次摘录 · EQG","Previous quotation · EQG"));input("ask");el("ask").focus();}};
function surface(key){
 return attached[key]?.item||{kind:"text",value:el(key).value};
}
function unpack(v){return Uint8Array.from(atob(v),x=>x.charCodeAt(0));}
function blob(v,mime){
 const url=URL.createObjectURL(new Blob([unpack(v)],{type:mime}));download.push(url);return url;
}
function canvas(){
 if(!paper||!positions)return;
 const area=el("drawing"),ctx=area.getContext("2d");
 area.width=paper.naturalWidth;area.height=paper.naturalHeight;ctx.drawImage(paper,0,0);
 if(el("overlay").checked){
  ctx.strokeStyle="#ab442d96";
  for(const [x,y,u,v] of positions.passage)ctx.strokeRect(x+.5,y+.5,u-x-1,v-y-1);
 }
}
el("overlay").onchange=canvas;
const notices={
 empty:["没有足够依据摘录","The reader withheld the quotation","模型没有找到把握足够的原句。请核对下方原文。","The evidence did not clear the model’s threshold. Check the source below."],
 no_passage:["未识别原文","No passage detected"],
 no_question:["未识别问题","No question detected"],
 question_limit:["问题太长","Question too long","请将问题缩短至 128 个字形。","Shorten the question to 128 marks."],
 window_limit:["请缩短原文或问题","Shorten the passage or question","此模型要求问题与原文合计不超过 509 个字形。","This reader handles up to 509 marks in total."]
};
async function present(v,id){
 if(version!==id)return;
 const files=v.outputs, record=JSON.parse(new TextDecoder().decode(unpack(files["positions.json"])));
 const page=new Image();
 page.src=blob(files["selection.png"],"image/png");
 await page.decode();if(version!==id)return;
 paper=page;positions=record;canvas();el("paper").hidden=false;
 el("saveJSON").href=blob(files["positions.json"],"application/json");
 const n=record.passage.length;
 el("count").textContent=say(n+" 个原文字形",n+" passage marks");
 el("timing").textContent=v.ms.toFixed(1)+" ms";
 if(v.status!=="complete"){
  const [a,b,c,d]=notices[v.status]||["未读出","Unable to read"];
  message(say(a,b),say(c,d)||say("请尝试清晰的横排文字。","Try a clearer horizontal print."));
  return;
 }
 const answer=el("marks");
 answer.src=blob(files["answer.png"],"image/png");
 await answer.decode();if(version!==id)return;
 answer.width=answer.naturalWidth*2;
 el("savePNG").href=answer.src;el("saveEQG").href=blob(files["answer.eqg"],"application/octet-stream");
 selected=files["answer.eqg"];
 el("notice").hidden=true;el("reply").hidden=false;
 const [lo,hi]=record.span;
 el("count").textContent=say("第 "+(lo+1)+"–"+hi+" 个字形，共 "+n+" 个","Marks "+(lo+1)+"–"+hi+" of "+n);
}
el("reader").onsubmit=async e=>{
 e.preventDefault();if(!released||busy)return;
 reset();const id=version;
 const payload={passage:surface("passage"),ask:el("combined").checked?null:surface("ask")};
 for(const p of Object.values(payload))if(p?.kind==="text"&&!p.value.trim())return message(say("请填入原文和问题","Enter a passage and a question"));
 busy=true;el("send").disabled=true;
 message(say("正在阅读…","Reading…"));
 try{
  const response=await fetch("/read",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
  if(!response.ok)throw Error();
  await present(await response.json(),id);
  if(id===version&&matchMedia("(max-width:820px)").matches)el("heading").scrollIntoView({block:"start"});
 }catch{
  if(version===id){reset();message(say("这次阅读未完成","Could not finish this reading"),say("请核对文件、文字长度和服务状态。","Check the file type, length and server."));}
 }finally{busy=false;el("send").disabled=false;}
};
el("reader").onkeydown=e=>{
 if(e.key==="Enter"&&(e.metaKey||e.ctrlKey)&&!e.isComposing){e.preventDefault();el("reader").requestSubmit();}
};
async function connect(){
 try{
  const r=await fetch("/model");if(!r.ok)throw Error();released=await r.json();
  el("connection").classList.add("live");
  el("connection").textContent=say("仅本机","On this device")+" · "+(released.coefficients/1e6).toFixed(2)+"M";
  el("tag").textContent=(released.experimental?say("实验模式 · ","Research · "):"")+
    (released.reader==="empty"?say("可拒答","May abstain"):say("直接摘录","Always quote"));
  el("rule").textContent=released.reader==="empty"?say("依据不足时可能拒答。","The reader may withhold the answer."):
    say("本模式会尝试摘录，即使原文没有答案。","This mode can quote a passage even when the answer is absent.");
  el("send").disabled=false;
 }catch{el("connection").textContent=say("已断开","Offline");message(say("请重新连接本机阅读器","Reconnect the local reader"));}
}
connect();
