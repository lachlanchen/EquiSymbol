"use strict";
const $=id=>document.getElementById(id);
const en=new URL(location.href).searchParams.get("lang")==="en";
const w=(cn,eng)=>en?eng:cn;
if(en) {
 document.documentElement.lang="en";document.title="Read and choose · EquiSymbol";
 $("lang").href="/choose";$("lang").hreflang="zh";$("lang").textContent="中文";
 $("quote").href="/?lang=en";document.querySelector(".brand").href="/choose?lang=en";
 $("marks").alt="Selected choice";$("drawing").setAttribute("aria-label","Location on the source sheet");
 for(const e of document.querySelectorAll("[data-en]"))e.textContent=e.dataset.en;
 for(const e of document.querySelectorAll("[data-hint]"))e.placeholder=e.dataset.hint;
}
const examples=[
 [
  "阅览室原定本周三整理书架。因屋顶漏水，整理时间改到周五。读者周三仍可正常借书，周五只收还书。",
  "这次整理书架改到哪天？",
  "本周三",
  "本周五",
  "下周三",
  "周末"
 ],
 [
  "阅览室原定本周三整理书架。因屋顶漏水，整理时间改到周五。读者周三仍可正常借书，周五只收还书。",
  "周五读者还可以做什么？",
  "借书",
  "修屋顶",
  "还书",
  "整理书架"
 ],
 [
  "弟弟想去海边，我想去山里。妈妈说只有两个人都把作业写完，明天才能出门。到了晚上，弟弟还没写完作文。",
  "按照妈妈的要求，明天他们能出门吗？",
  "可以去海边",
  "可以去山里",
  "他们明天都没有作业",
  "还不能出门"
 ],
 [
  "阿宁把书包放在门边，把钥匙放在书包的外袋。出门前，她怕下雨，把钥匙换到了外套的内袋。",
  "阿宁最后把钥匙放在哪里？",
  "外套的内袋",
  "书包的外袋",
  "门上",
  "鞋柜里"
 ],
 [
  "阿宁把书包放在门边，把钥匙放在书包的外袋。出门前，她怕下雨，把钥匙换到了外套的内袋。",
  "阿宁为什么换了放钥匙的地方？",
  "书包丢了",
  "门锁坏了",
  "担心会下雨",
  "有人要借钥匙"
 ],
 [
  "列车到达时，雨已经停了。司机说这场雨只下了十分钟，站台上的旅客都收起了伞。",
  "旅客为什么收起伞？",
  "雨停了",
  "风太大",
  "忘了带伞",
  "司机在催他们"
 ],
 [
  "北门只允许车辆驶出，南门只允许车辆驶入。东门正在维修，西门只供行人通行。",
  "小林开车来接人，该从哪个门进入？",
  "北门",
  "东门",
  "西门",
  "南门"
 ],
 [
  "北门只允许车辆驶出，南门只允许车辆驶入。东门正在维修，西门只供行人通行。",
  "小林接到人以后开车从哪里离开？",
  "西门",
  "北门",
  "南门",
  "东门"
 ]
];
const strings=[$("message").textContent,$("tip").textContent];
const shown={png:"answer.png",eqg:"answer.eqg",page:"page.png",record:"reading.json",stream:"sheet.eqs"};
const urls=[];let page=null,selected=null,source=null,attachUrl="",geometry=null;
let rev=0,loadId=0,trial=-1,pending=false,ready=false;
function info(a,b=""){
 $("notice").hidden=false;$("message").textContent=a;$("tip").textContent=b;
 $("reply").hidden=true;
}
function clearResult() {
 ++rev;
 urls.splice(0).forEach(u=>URL.revokeObjectURL(u));
 page=selected=geometry=null;$("ms").textContent="";info(...strings);
}
function edited(){trial=-1;$("example").textContent=w("试用示例","Try an example");clearResult();}
function choose(payload=null,title="",preview=null){
 ++loadId;clearResult();
 source=payload;
 $("typed").hidden=!!source;$("attached").hidden=!source;
 $("print").hidden=!!source;$("layout").hidden=source?.kind!=="image";
 $("filename").textContent=title;$("photo").hidden=!preview;
 if(attachUrl)URL.revokeObjectURL(attachUrl);attachUrl="";
 $("photo").removeAttribute("src");
 if(preview){attachUrl=URL.createObjectURL(preview);$("photo").src=attachUrl}
 $("saved").hidden=!!preview;
}
function setFields(vals) {
 choose();$("text").value=vals[0];$("query").value=vals[1];
 $("answers").value=vals.slice(2).join("\n");
}
function showError(s){info(w("未能读取","Could not read this sheet"),s);}
async function attach(file){
 if(!file)return;
 const id=++loadId;
 edited();
 try{
  if(file.size>15*1024*1024)throw Error();
  const name=file.name.toLowerCase();
  if(name.endsWith(".json")) {
   const parsed=JSON.parse(await file.text());
   if(id!==loadId)return;
   const a=Array.isArray(parsed)?parsed:parsed.fields;
   if(!Array.isArray(a)||a.length<4||a.length>8||!a.every(v=>typeof v==="string"||Array.isArray(v)))throw Error();
   if(a.every(x=>typeof x==="string"&&!/[\r\n]/.test(x)))return setFields(a);
   return choose({kind:"fields",fields:a,face:parsed.face||"square"},file.name);
  }
  const saved=name.endsWith(".eqs");
  if(!saved&&!["image/png","image/webp","image/jpeg"].includes(file.type))throw Error();
  const data=await new Promise((ok,fail)=>{const r=new FileReader();r.onload=()=>ok(String(r.result).split(",")[1]);r.onerror=fail;r.readAsDataURL(file)});
  if(id===loadId)choose({kind:saved?"sheet":"image",data},file.name,saved?null:file);
 }catch{if(id===loadId)showError(w("请使用小于 15 MiB 的题图、EQS 或 JSON 文件。","Choose a sheet image, EQS or JSON file under 15 MiB."))}
}
function paint(){
 if(!page||!geometry)return;
 const c=$("drawing"); c.width=page.naturalWidth;c.height=page.naturalHeight;
 const ctx=c.getContext("2d");ctx.drawImage(page,0,0);
 const outline=$("cuts").checked;
 for(const [x,y,r,z] of geometry.layout.cells){
   const hit=geometry.source_boxes.some(v=>v[0]===x&&v[1]===y);
   if(hit){
    ctx.fillStyle="rgba(14,178,123,.16)";ctx.fillRect(x,y,r-x,z-y);
    ctx.fillStyle="#138967";ctx.fillRect(x,z-2,r-x,2);
   }
   if(outline){ctx.strokeStyle=hit?"#00775e":"#749ca7";ctx.lineWidth=1;ctx.strokeRect(x+.5,y+.5,r-x-1,z-y-1)}
 }
}
function blob(value,type){
 const chars=atob(value),bytes=new Uint8Array(chars.length);
 for(let i=0;i<bytes.length;i++)bytes[i]=chars.charCodeAt(i);
 const u=URL.createObjectURL(new Blob([bytes],{type}));
 urls.push(u);return u;
}
async function submit(){
 if(!ready||pending)return;
 clearResult();const id=rev;
 try{
  pending=true;$("send").disabled=true;
  const fields=[$("text").value,$("query").value,...$("answers").value.split(/\r?\n/).map(t=>t.trim()).filter(Boolean)];
  if(!source&&(!fields[0].trim()||!fields[1].trim()||fields.length<4||fields.length>8)){
    return showError(w("请填写原文和问题，并逐行输入 2 至 6 个选项。","Enter a passage, a question and two to six choices on separate lines."));
  }
  const request=source?{...source,layout:$("detect").value}:{kind:"fields",face:$("style").checked?"proportional":"square",fields};
  info(w("正在读题…","Reading…"));
  const r=await fetch("/choice",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(request)});
  const reply=await r.json();if(id!==rev)return;
  if(!r.ok)return showError(r.status===429?w("读者正在处理其他题目，请稍后再试。","The reader is busy. Please retry."):w("请检查文件格式和题目长度。可打开排版说明。","Check the file, print layout and length. See the photo instructions."));
  $("ms").textContent=Math.round(reply.ms)+" ms";
  if(reply.status!=="complete"){
   const s={incomplete_ink:w("字形未能还原完整的题面。","The detected marks left ink unaccounted for."),overflow:w("请缩短题面。","Try a shorter sheet."),layout:w("各部分之间需要留出两行空白。","Leave two blank lines between each of the fields.")};
   return showError(s[reply.status]||w("请使用清晰的单栏横排文字。","Use a single column of clean horizontal print."));
  }
  for(const [k,v] of Object.entries(shown))$(k).href=blob(reply.outputs[v],v.endsWith(".png")?"image/png":v.endsWith(".json")?"application/json":"application/octet-stream");
  const frame=new Image();frame.src=$("page").href;$("marks").src=$("png").href;
  await Promise.all([frame.decode(),$("marks").decode()]);
  if(id!==rev)return;
  geometry=JSON.parse(atob(reply.outputs["reading.json"]));
  page=frame;selected=reply.outputs["sheet.eqs"];
  $("count").textContent=reply.marks+w(" 个字形"," glyphs");
  $("ordinal").textContent=w("选项 ","Choice ")+reply.ordinal+" / "+reply.options+(reply.tie?w("（同分）"," (tie)"):"");
  paint();$("notice").hidden=true;$("reply").hidden=false;
  if(window.innerWidth<820)$("heading").scrollIntoView({block:"start"});
 }catch{if(id===rev)showError(w("请检查本机阅读器的运行状态。","Check the local reader and try again."))}
 finally{pending=false;$("send").disabled=!ready;}
}
$("reader").onsubmit=e=>{e.preventDefault();submit()};
$("again").onclick=()=>{if(selected){choose({kind:"sheet",data:selected},"sheet.eqs");submit()}};
$("clear").onclick=()=>{setFields(["",""]);edited();$("text").focus()};
$("cuts").onchange=paint;
$("example").onclick=()=>{let i=(trial+1)%examples.length;setFields(examples[i]);trial=i;$("example").textContent=w("下一题","Next example")+" · "+(i+1)+"/"+examples.length};
for(const k of ["text","query","answers","style","detect"])$(k).oninput=()=>{++loadId;edited()};
$("picker").onchange=e=>{attach(e.target.files[0]);e.target.value=""};
$("load").onkeydown=e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();$("picker").click()}};
document.addEventListener("paste",e=>{const f=e.clipboardData?.files?.[0];if(f){e.preventDefault();attach(f)}});
document.addEventListener("keydown",e=>{if((e.metaKey||e.ctrlKey)&&e.key==="Enter"&&!e.isComposing){e.preventDefault();submit()}});
fetch("/choice/model").then(r=>r.json()).then(spec=>{
 if(!spec.coefficients)throw Error();
 $("tag").textContent=({full:w("全注意力","Full"),shared:w("共享","Shared"),repeat:w("重复","Repeat")})[spec.arm]+" · "+(spec.coefficients/1e6).toFixed(2)+"M · "+w("研究版","Research");
 ready=true;$("send").disabled=false;
}).catch(()=>{$("tag").textContent=w("未连接","Offline");showError(w("请启动本机阅读器。","Start the local reader."))});
