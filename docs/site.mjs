const $=id=>document.getElementById(id);
const micro=new URLSearchParams(location.search).get("model")==="micro";
let en=false, worker, busy=false, ready=false, count=0, groupIndex=-1, law=Array(256).fill(1/256);
const presets=["The little fox found a key under the snow.","Mia opened her umbrella. Inside it was","On the moon, a small mouse planted a seed."];
const lang=(a,b)=>en?b:a;
let comparisonData;
function wheel(){
  const canvas=$("wheel"),ctx=canvas.getContext("2d"),w=canvas.width,h=canvas.height;
  ctx.clearRect(0,0,w,h);
  const x=w/2,y=h/2,peak=Math.max(...law);
  ctx.strokeStyle="#c5cbba";ctx.lineWidth=1;ctx.beginPath();ctx.arc(x,y,58,0,Math.PI*2);ctx.stroke();
  for(let i=0;i<law.length;i++){
    const angle=i*Math.PI*2/256-Math.PI/2,cs=Math.cos(angle),sn=Math.sin(angle);
    const radius=58+29*Math.sqrt(law[i]/peak);
    ctx.strokeStyle=i===groupIndex?"#ac432f":ready?"#456952":"#798e76";ctx.lineWidth=i===groupIndex?3:1;
    ctx.beginPath();ctx.moveTo(x+cs*60,y+sn*60);ctx.lineTo(x+cs*radius,y+sn*radius);ctx.stroke();
  }
  ctx.fillStyle="#a83e28";ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fill();
  if(groupIndex>=0){
    const a=groupIndex*Math.PI*2/256-Math.PI/2;
    ctx.strokeStyle="#aa4d36";ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+Math.cos(a)*58,y+Math.sin(a)*58);ctx.stroke();
  }
}
function status(text,err=false){$("status").textContent=text;$("status").className="status"+(err?" error":"");}
function language(){
  document.documentElement.lang=en?"en":"zh-Hans";
  $("switchModel").textContent=micro?lang("10.54M 版","10.54M edition"):lang("1.03M 版","1.03M edition");
  $("switchModel").href=micro?"./":"?model=micro";
  if(micro)$("paper").href="https://github.com/lachlanchen/EquiSymbol/blob/main/paper/tenfold.pdf";
  $("chatLink").textContent=lang("视觉对话 ↗","Native visual chat ↗");
  $("language").textContent=lang("English","中文");$("paper").textContent=lang("论文 ↗","Paper ↗");
  $("heading").textContent=lang("给故事写个开头。","Start a little story.");
  $("description").textContent=lang("一只狐狸、一把钥匙，或者一场意外的雨。写下第一句，让从零训练的英文小模型在你的浏览器里接着写。","A fox, a lost key, a sudden shower. Write the first line and let a small English model, trained from scratch, continue it in your browser.");
  $("wheelCaption").textContent=groupIndex<0?lang("256 组符号 · 初始均匀示意","256 symbol groups · uniform illustration"):lang("模型的组概率 · 已选组 ","Predicted group mass · chosen ")+groupIndex;
  $("promptLabel").textContent=lang("英文故事开头","Your opening line");$("outputLabel").textContent=lang("模型手稿","The manuscript");
  $("resume").textContent=lang("再写一段 ↗","Write another paragraph ↗");$("generate").textContent=lang("开始续写 ↗","Continue story ↗");$("stop").textContent=lang("停止","Stop");$("seedLabel").textContent=lang("种子","Seed");$("tempLabel").textContent=lang("采样温度","Temperature");
  $("downloadHint").textContent=lang("首次使用会下载模型，之后在本地计算。","First use downloads the weights. Generation runs on this device.");
  $("foot").textContent=lang("等距身份编码 · 按上下文学习概率","Equidistant identities · learned probabilities");$("evidence").textContent=lang("训练与测试记录 ↗","Training and evaluation ↗");
  document.querySelectorAll("[data-preset]").forEach((b,i)=>b.textContent=lang(["狐狸与钥匙","伞里的秘密","月亮上的种子"][i],["Fox & key","Umbrella","Moon seed"][i]));
  showComparison();
  if(!busy && !count)status(lang("等待你的第一句","Ready for an opening line"));
}
function controls(on){
  busy=on;$("temp").disabled=on;$("seed").disabled=on;if(on)$("resume").hidden=true;$("generate").disabled=on;$("stop").hidden=!on;$("prompt").disabled=on;
  document.querySelectorAll("[data-preset]").forEach(b=>b.disabled=on);
}
function newWorker(){
  const workerUrl=new URL("./worker.mjs?v=tenfold1",import.meta.url);
  if(micro)workerUrl.searchParams.set("model","micro");
  worker=new Worker(workerUrl,{type:"module"});
  worker.onerror=e=>{controls(false);status(e.message||"Worker failed",true);worker.terminate();worker=null;ready=false;};
  worker.onmessage=({data})=>{
    if(data.type==="loading")status(lang("正在下载并校验模型…","Downloading and verifying weights…"));
    if(data.type==="ready"){ready=true;$("story").dataset.weights=data.weights;status(lang("模型已载入 · 正在读取开头","Model loaded · reading the prompt"));}
    if(data.type==="token"){
      count=data.count;$("story").textContent=data.text;$("counter").textContent=count+" tokens";law=data.root;groupIndex=data.group;wheel();
      $("wheelCaption").textContent=lang("模型的组概率 · 已选组 ","Predicted group mass · chosen ")+groupIndex;
      status(lang("正在本地生成","Generating on this device"));
    }
    if(data.type==="done"){controls(false);$("resume").hidden=data.reason!=="limit";status(data.reason==="eos"?lang("模型已结束故事","Model emitted end of story"):lang("已到本轮长度上限","Generation limit reached"));}
    if(data.type==="error"){controls(false);status(data.message,true);}
  };
}
$("generate").onclick=()=>{
  const prompt=$("prompt").value;
  if(!prompt.trim()){status(lang("请先输入一句英文。","Enter an opening line."),true);return;}
  if(!$("seed").checkValidity()||!$("seed").value){status(lang("请输入有效的正整数种子。","Enter a valid positive seed."),true);return;}
  controls(true);count=0;$("echo").textContent=prompt;$("story").textContent="";$("counter").textContent="0 tokens";status(lang("正在读取开头…","Reading the prompt…"));
  if(!worker)newWorker();
  worker.postMessage({action:"start",prompt,temperature:$("temp").value,seed:Number($("seed").value)});
};
$("resume").onclick=()=>{
  if(busy || !worker)return;
  controls(true);
  status(lang("正在接着写…","Continuing the story…"));
  worker.postMessage({action:"continue"});
};
for(const id of ["prompt","seed","temp"]){
  $(id).addEventListener("input",()=>{$("resume").hidden=true;});
}
$("stop").onclick=()=>{if(worker){worker.terminate();worker=null;ready=false;}controls(false);status(lang("已停止","Stopped"));};
$("temp").oninput=()=>{$("tempValue").textContent=Number($("temp").value).toFixed(2);};
$("language").onclick=()=>{en=!en;language();};
document.querySelectorAll("[data-preset]").forEach(b=>b.onclick=()=>{$("resume").hidden=true;$("prompt").value=presets[Number(b.dataset.preset)];$("prompt").focus();});
function node(tag,text){
  const element=document.createElement(tag);
  element.textContent=text;
  return element;
}
function showComparison(){
  $("comparisonHeading").textContent=lang("同一个开头，三个模型","One opening, three models");
  $("sampleLabel").textContent=lang("选择开头","Choose an opening");
  $("rawScores").textContent=lang("实验原始数据 ↗","Original measurements ↗");
  if(!comparisonData)return;
  const d=comparisonData;
  const names=micro?[["micro","EquiSymbol Micro"],["reference","EquiSymbol 10.54M"],["minimind","MiniMind-3 63.91M"]]:[["radial","EquiSymbol"],["flat",lang("传统 softmax","Tied flat softmax")],["qwen","Qwen3-0.6B"]];
  $("compareNote").textContent=lang("以下是同一组固定开头的实测续写。三个模型均使用温度 0.8 和种子 23。下表是每个 UTF-8 字节的预测损失，数值越低越好。","Recorded continuations from the same openings, each sampled at temperature 0.8 with seed 23. The table reports prediction loss in bits per UTF-8 byte. Lower is better.");
  const choice=$("samplePrompt");
  if(!choice.options.length)d.samples.forEach((s,i)=>choice.add(new Option(s.prompt,String(i))));
  const answers=d.samples[choice.selectedIndex].answers;
  $("samples").replaceChildren(...names.map(([key,label])=>{
    const card=document.createElement("article");
    card.append(node("h3",label),node("p",answers[key]));return card;
  }));
  const table=$("scores");
  table.replaceChildren();
  const row=table.insertRow();
  row.append(node("th",lang("测试文本","Test text")),...names.map(([,s])=>node("th",s)));
  for(const [set,label] of [["stories","TinyStories × "+d.n_stories],["wiki","WikiText × "+d.n_wiki]]){
    const r=table.insertRow();
    r.append(node("th",label),...names.map(([key])=>node("td",d.scores[set][key].toFixed(3))));
  }
}
$("samplePrompt").onchange=showComparison;
fetch(micro?"./micro/comparison.json":"./comparison.json",{cache:"no-cache"}).then(r=>{if(!r.ok)throw Error(r.status);return r.json();}).then(d=>{
  comparisonData=d;
  $("modelName").textContent=(micro?"EquiSymbol Micro / ":"EquiSymbol / ")+(d.parameters/1e6).toFixed(2)+"M";
  $("rawScores").href="https://github.com/lachlanchen/EquiSymbol/tree/main/"+d.source;
  $("evidence").href=$("rawScores").href;
  showComparison();
}).catch(()=>{$("comparison").hidden=true;});
language();wheel();
