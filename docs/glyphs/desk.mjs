const $=id=>document.getElementById(id);
const labels=["甲骨文","金文","春秋文字","战国文字","篆书","隶书"];
async function hasChat() {
  if (location.hostname === "lachlan.lazying.art" || location.hostname.endsWith(".github.io")) return false;
  try {
    const response = await fetch("../healthz", {signal: AbortSignal.timeout(5000)});
    return response.ok && (await response.json()).assets_verified === true;
  } catch { return false; }
}
const local = await hasChat();
const worker=new Worker("./worker.mjs",{type:"module"});
const pending=new Map();let serial=0,current=null,turns=[];
worker.onmessage=({data})=>{const cb=pending.get(data.id);if(cb){pending.delete(data.id);data.error?cb.reject(Error(data.error)):cb.resolve(data)}};
worker.onerror=e=>{for(const cb of pending.values())cb.reject(Error(e.message));pending.clear()};
const decode=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
function canvas(w,h){const c=document.createElement("canvas");c.width=w;c.height=h;return c}
function paint(c,ink,gain){const ctx=c.getContext("2d"), im=ctx.createImageData(c.width,c.height);
  for(let i=0;i<ink.length;i++){const g=255-gain*ink[i];im.data.set([g,g,g,255],4*i)}ctx.putImageData(im,0,0);return c}
function unpack(bytes){return Uint8Array.from({length:4096},(_,i)=>(bytes[i>>3]>>(7-(i%8)))&1)}
function norm(c){
  const g=c.getContext("2d").getImageData(0,0,c.width,c.height).data;
  const gray=new Uint8Array(c.width*c.height), border=[];
  for(let i=0;i<gray.length;i++){gray[i]=(g[i*4]*.299+g[i*4+1]*.587+g[i*4+2]*.114)*g[i*4+3]/255+255-g[i*4+3];
    if(i<c.width||i>=gray.length-c.width||i%c.width===0||i%c.width===c.width-1)border.push(gray[i]);}
  border.sort((a,b)=>a-b);const light=border[border.length>>1]>127;
  let x0=c.width,y0=c.height,x1=-1,y1=-1;
  for(let i=0;i<gray.length;i++){gray[i]=light?255-gray[i]:gray[i];if(gray[i]>=64){let x=i%c.width,y=Math.floor(i/c.width);x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)}}
  if(x1<x0)throw Error("图片中未找到笔画");
  const img=paint(canvas(c.width,c.height),gray,1),out=canvas(32,32),ctx=out.getContext("2d");ctx.fillStyle="white";ctx.fillRect(0,0,32,32);
  const w=x1-x0+1,h=y1-y0+1,scale=30/Math.max(w,h),dw=Math.max(1,Math.round(w*scale)),dh=Math.max(1,Math.round(h*scale));
  ctx.drawImage(img,x0,y0,w,h,(32-dw)>>1,(32-dh)>>1,dw,dh);
  const buf=ctx.getImageData(0,0,32,32).data;return Uint8Array.from({length:1024},(_,i)=>255-buf[i*4]);
}
async function upload(f){if(f.size>8e6)throw Error("图片须小于 8 MB");const b=await createImageBitmap(f);try{const s=Math.min(1,800/Math.max(b.width,b.height)),c=canvas(Math.max(1,Math.round(b.width*s)),Math.max(1,Math.round(b.height*s)));c.getContext("2d").drawImage(b,0,0,c.width,c.height);return norm(c)}finally{b.close()}}
function typed(c){const p=canvas(100,100),ctx=p.getContext("2d");ctx.fillStyle="white";ctx.fillRect(0,0,100,100);ctx.font='66px "Noto Sans CJK SC",sans-serif';ctx.fillStyle="black";ctx.fillText(c,10,78);return norm(p)}
function elem(tag,t){const e=document.createElement(tag);e.textContent=t;return e}
let graph;
async function parts(head, data) {
  const entry = data?.shuowen?.[0];
  if (!entry) return [];
  graph ??= fetch("./components.json").then(r => {
    if (!r.ok) throw Error("无法读取构件索引");
    return r.json();
  }).catch(err => { graph = null; throw err; });
  const item = (await graph).items[head];
  return item && item[0] === entry[0] ? item[1] : [];
}
function show(s){
  const d=s.data; $("study").hidden=false;$("chat").hidden=!local;$("chatlink").hidden=local;
  paint($("modern"),s.ink,1);$("title").textContent=s.head||"上传字形";$("definition").textContent=d?.definition?"Unihan · "+d.definition:"";
  const grid=$("grid");grid.replaceChildren(elem("strong","类别"),...labels.map(t=>elem("strong",t)));
  for(const [name,model] of [["模型预测",true],["馆藏实例",false]]){
    const axis=elem("span",name);axis.className="axis";grid.append(axis);
    for(let i=0;i<6;i++){const cell=elem("div","");cell.className=model?"pred":"spec";
      if(model)cell.append(paint(canvas(32,32),s.images[i],255));
      else if(d?.forms[i]){cell.title=d.forms[i][0];cell.append(paint(canvas(64,64),unpack(decode(d.forms[i][1])),255))}
      else cell.textContent="无记录";grid.append(cell);}
  }
  const edges = $("edges"); edges.replaceChildren();
  for (const [part, role] of s.parts) {
    const link = elem("a", part+" · "+role);
    link.href = "?char="+encodeURIComponent(part);
    edges.append(link,document.createTextNode("　"));
  }
  $("parts").hidden = !s.parts.length;
  $("enclose").hidden = !s.parts.length || $("mode").value==="native";
  $("withparts").checked = false;
  $("withparts").disabled = false;
  const entry=d?.shuowen?.[0];$("book").textContent=entry?"《说文解字》卷"+entry[1]+" · "+entry[2]:"";
  $("origin").textContent=d?.origin?"Wiktionary · "+d.origin:"";$("reading").hidden=!entry&&!d?.origin;
  $("wikilink").href="https://en.wiktionary.org/wiki/"+encodeURIComponent(s.head)+"#Glyph_origin";
  $("status").textContent="本机推理 "+s.ms.toFixed(0)+" ms · "+(s.file?"上传图片":d?"Noto 现代字形":"浏览器字体")+(d?(d.fit===true?" · 训练中见过此字":d.fit===false?" · 此字为留出字族":" · 此字未用于训练"):"");
}
async function study(e){e?.preventDefault();const head=$("head").value.trim(),file=$("file").files[0];
  if(head&&!/^\p{Script=Han}$/u.test(head)||!file&&!head){$("status").textContent="请输入一个汉字，或上传一张单字图片。";return}
  const id=++serial;$("run").disabled=true;$("status").textContent="正在读取字形并运行模型…";
  try{let data=null;
    if(head){const r=await fetch("./sources/"+(head.codePointAt(0)%128)+".json");if(!r.ok)throw Error("馆藏索引暂时无法读取");data=(await r.json())[head]??null;}
    const ink=file?await upload(file):data?decode(data.ink):typed(head);
    const result=await new Promise((resolve,reject)=>{pending.set(id,{resolve,reject});worker.postMessage({id,ink})});
    const components=await parts(head,data).catch(()=>[]);
    current={head,data,file:!!file,ink,parts:components,...result};turns=[];$("turns").replaceChildren();show(current);
  }catch(e){$("status").textContent=e.message;$("study").hidden=true;$("chat").hidden=true;current=null}
  finally{$("run").disabled=false}
}
export function page(s){
  const blocks=[s.data?.definition&&"Unihan: "+s.data.definition,...(s.data?.shuowen||[]).slice(0,1).map(r=>"《说文解字》卷"+r[1]+"："+r[2]),s.data?.origin&&"Wiktionary: "+s.data.origin].filter(Boolean);
  const c=canvas(920,Math.max(850,360+blocks.reduce((n,t)=>n+48+34*Math.ceil(Array.from(t).length/27),0))),ctx=c.getContext("2d");ctx.fillStyle="white";ctx.fillRect(0,0,c.width,c.height);ctx.fillStyle="black";ctx.font="bold 36px sans-serif";ctx.fillText(s.head||"上传的字形",25,56);ctx.drawImage(paint(canvas(32,32),s.ink,1),810,12,64,64);ctx.font="22px sans-serif";
  ctx.fillText("EVOBC 馆藏实例 · 各栏分别标注资料类别",25,100);
  let count=0;
  for(let i=0;i<6;i++){const f=s.data?.forms[i];if(!f)continue;const x=25+count++*145;ctx.font="20px sans-serif";ctx.fillText(labels[i],x,142);ctx.drawImage(paint(canvas(64,64),unpack(decode(f[1])),255),x,158,112,112)}
  let y=307;ctx.font="24px sans-serif";
  for(const text of blocks){let row="";for(const ch of text){if(ctx.measureText(row+ch).width>865){ctx.fillText(row,25,y);y+=34;row=""}row+=ch}ctx.fillText(row,25,y);y+=46}
  const out=canvas(920,Math.min(c.height,y+6));out.getContext("2d").drawImage(c,0,0);return out;
}
$("choose").onsubmit=study;
$("file").onchange=()=>{if($("file").files[0])$("head").value=""};
$("chatlink").onclick=event=>{
  try { sessionStorage.setItem("equisymbol-native-page",page(current).toDataURL("image/png")); }
  catch (error) { event.preventDefault(); $("status").textContent="图片暂存失败，可以下载资料页后在对话页上传。"; }
};
$("download").onclick=()=>{const a=document.createElement("a");a.href=page(current).toDataURL();a.download=(current.head||"glyph")+"-sources.png";a.click()};
$("mode").onchange=()=>{
  turns=[];$("turns").replaceChildren();$("withparts").checked=false;$("withparts").disabled=false;
  $("enclose").hidden=!current?.parts.length || $("mode").value==="native";
};
$("ask").onsubmit=async e=>{e.preventDefault();const q=$("question").value.trim();if(!local||!q||!current)return;
  const button=e.submitter;button.disabled=true;$("run").disabled=true;$("mode").disabled=true;
  const entry={role:"user",text:q};if(!turns.length){
    entry.image=page(current).toDataURL("image/png").split(",")[1];
    if($("mode").value!=="native" && $("withparts").checked && current.parts.length){
      const fields=current.parts.map(([part,role])=>part+"（"+role+"）").join("、");
      entry.text="附图所引《说文》条目构件标注："+fields+"。\n"+q;
    }
  }
  $("withparts").disabled=true;
  const status=elem("p","正在生成回答…");$("turns").append(status);
  try{const r=await fetch("/v1/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({messages:[...turns,entry],reader:$("mode").value,max_tokens:224})});
    const answer=await r.json();if(!r.ok)throw Error(answer.detail||"生成失败");
    turns.push(entry,{role:"assistant",text:answer.text});status.textContent=q;$("turns").append(elem("p",answer.text));
    if(answer.predicted_ink_png){
      const detail=document.createElement("details"), summary=elem("summary","查看模型逐步生成的字形");
      const ink=new Image();ink.alt="模型在各次输出时预测的像素，按从左至右、从上至下排列";
      ink.src="data:image/png;base64,"+answer.predicted_ink_png;
      ink.style.maxWidth="100%";detail.append(summary,ink);$("turns").append(detail);
    }$("question").value="";
  }catch(err){status.textContent=err.message;$("withparts").disabled=turns.length>0}finally{button.disabled=false;$("run").disabled=false;$("mode").disabled=false}};
const initial=new URLSearchParams(location.search).get("char");if(initial)$("head").value=initial;
study();
