"use strict";
const by = id => document.getElementById(id);
const args = new URLSearchParams(location.search);
let zh = (args.get("lang") || navigator.language).startsWith("zh");
const t = (en, cn) => zh ? cn : en;
const examples = [
    ["For the first entry, show the actual drawing and then type out the Chinese heading.",
     "第一格，先给我例字的原图，再把题签打成文字。"],
    ["For the first entry, type out the Chinese heading and then show the actual drawing.",
     "第一格，先把题签打成文字，再给我例字的原图。"],
    ["For the final entry, reproduce the drawing and then clip its caption as an image.",
     "最后一种写法，先把书里那个字截出来，再把题签裁成小图。"]
];
const labels = {
    drawing: ["Drawing", "字形"],
    label: ["Caption", "题签图"],
    type: ["Typeset", "转写"],
};
const messages = {
    empty: ["The reader found no matching entry.", "阅读器没有找到匹配的条目。"],
    outside_column: ["The predicted position is outside this column.", "预测的位置超出了这一列。"],
    no_caption: ["The chosen entry lacks a caption crop.", "所选条目没有截到题签。"],
    unreadable_caption: ["The reader could not identify a label for this entry. Try asking for a picture of the caption.", "阅读器无法辨认该题签。可以试试直接索取题签图。"],
    no_plate: ["No illustrated column detected.", "没有识别出字形栏。"],
    no_column: ["No separate drawing column detected.", "没有识别出独立的字形栏。"],
    too_many: ["The reader found too many marks for one column.", "检测到的字形超过一栏容量。"],
    unresolved: ["The reader could not locate that entry.", "阅读器未能定位该条目。"],
    same_pixels: ["The reader could not distinguish these marks.", "阅读器未能区分这些字形。"]
};
let source, nameOfPage, upright, plane, report, chosen, originalText, error, loading=false;
const query = by("query"), scan = by("scan"), file = by("file"), sheet = by("leaf");
const lang = () => zh ? 1 : 0;
const setText = (id, val) => { by(id).textContent=val; };
function notice() {
    setText("state",loading ? t("Reading…","读取中…") : report ?
        (report.record.reader.result ? t("Local · paired reader", "本机 · 字形题签阅读") :
            t("Local · experimental reader","本机 · 实验版阅读")) :
        t("Local · CPU", "本机 · CPU"));
    setText("attachment", file.files.length ? t("Remove file","移除文件") : t("Attach a question","使用文件提问"));
    setText("ask", loading ? t("Reading…","正在读取…") : t("Read page","读取书页"));
    for (const item of document.querySelectorAll("button, input, textarea"))
        item.disabled=loading;
    setText("where", source ? [nameOfPage,plane.naturalWidth+" × "+plane.naturalHeight,
        report && t("Upright view","正向书页")].filter(Boolean).join("   ·   ") : "");
    setText("status",error || (loading ? t("Looking for drawings and captions…","正在寻找字形和题签…") :
        report ? "" : t("Choose a page, then ask a question.","选择书页后即可提问。")));
}
function language() {
    document.documentElement.lang=t("en","zh-Hans");
    document.title=t("Illustrations","字形与题签")+" · EquiSymbol";
    document.querySelectorAll("[data-i]").forEach(el=>el.textContent=el.dataset.i.split("|")[lang()]);
    setText("lang",t("中文","English"));
    refresh();
}
function reset() {
    report=null;
    error="";
    if (source) plane=upright;
    chosen=-1;
    refresh();
}
function paint() {
    sheet.hidden=!source;
    by("blank").hidden=!!source;
    if (!source) return;
    const w=plane.naturalWidth,h=plane.naturalHeight;
    // Leave source pixels untouched in the file. Highlight only the displayed canvas.
    const scale=Math.min(1,2250/Math.max(w,h));
    sheet.width=Math.round(w*scale);
    sheet.height=Math.round(h*scale);
    const ctx=sheet.getContext("2d");
    ctx.scale(sheet.width/w,sheet.height/h);
    ctx.drawImage(plane,0,0);
    if (!report) return;
    const sw=Math.max(2,Math.max(w,h)/480);
    report.record.pieces.forEach((run,i)=>{
        const [a,b,c,d]=run.box;
        ctx.lineWidth=sw*(i===chosen?1.55:1);
        ctx.strokeStyle=i===chosen?"#ba3521":"#156c64";
        ctx.fillStyle=i===chosen?"rgba(221,77,34,.12)":"rgba(31,130,120,.07)";
        ctx.fillRect(a,b,c-a,d-b);
        ctx.strokeRect(a-sw,b-sw,c-a+sw*2,d-b+sw*2);
    });
}
function image(b64,type="image/png") { return "data:"+type+";base64,"+b64; }
function decoded(url) {
    const out=new Image();
    out.src=url;
    return out.decode().then(()=>out);
}
function payload(f) {
    if (!f || f.size===0 || f.size>(24<<20))
        throw Error(t("Choose a file under 24 MiB.","请选择小于 24 MiB 的文件。"));
    return new Promise((ok,bad)=>{
        const r=new FileReader();
        r.onerror=()=>bad(r.error);
        r.onload=()=>ok(r.result.split(",",2)[1]);
        r.readAsDataURL(f);
    });
}
let urls=[];
function download(el,f,data=null,type=null) {
    const raw=data===null ? Uint8Array.from(atob(report.files[f]),ch=>ch.charCodeAt(0)) : data;
    const blob=new Blob([raw],{type:type||(f.endsWith(".png")?"image/png":"application/octet-stream")});
    const url=URL.createObjectURL(blob);
    urls.push(url);
    el.href=url;
    el.download=f.split("/").pop();
    return el;
}
function newText(tag,value,style=null) {
    const el=document.createElement(tag);
    if (style) el.className=style;
    if (value!=null) el.textContent=value;
    return el;
}
function highlight(index) {
    chosen=index;
    paint();
    document.querySelectorAll(".run").forEach((node,i)=>node.setAttribute("aria-pressed",String(i===index)));
}
function showPiece(run,i) {
    const fig=newText("figure"), btn=newText("button",null,"run "+run.kind);
    btn.type="button";
    const label=labels[run.kind][lang()];
    const band=newText("span",null,"info");
    band.append(newText("span",(i+1)+" · "+label),
        newText("span",t("Row "+(run.address+1),"第 "+(run.address+1)+" 行")));
    const art=new Image();
    art.alt=label;
    art.src=image(report.files[run.file]);
    btn.append(band,art);
    btn.addEventListener("click",()=>highlight(i));
    const foot=newText("figcaption");
    if (run.text) foot.append(newText("b",run.text));
    foot.append(download(newText("a",t("Source","原图")),run.original),download(newText("a",".eqg"),run.glyphs));
    fig.append(btn,foot);
    by("runs").append(fig);
}
function refresh() {
    notice();
    paint();
    urls.forEach(url=>URL.revokeObjectURL(url));
    urls=[];
    by("elapsed").textContent="";
    by("downloads").hidden=by("trace").hidden=!report;
    by("runs").replaceChildren();
    if (!report) {
        by("seen").removeAttribute("src");
        by("trace").open=false;
        return;
    }
    const {record:r,files}=report, {response:rsp}=r;
    const n=r.camera.items.length;
    setText("elapsed", Math.round(r.seconds.end*1000)+" ms");
    const status=rsp.status==="selected" ?
        t("Click a mark to locate its source on the page.","点选一个字形或题签可在原页定位。") :
        (messages[rsp.status]?.[lang()] || t("Reader stopped","读取停止")+" · "+rsp.status);
    setText("status",t(n+" entries detected. ","检测到 "+n+" 个条目。")+status);
    r.pieces.forEach(showPiece);
    highlight(chosen);
    for (const [id,f] of [["stream","answer.eqg"],["preview","answer.png"],["again","question.eqg"]]) {
        by(id).hidden=!(f in files);
        if (!by(id).hidden) download(by(id),f);
    }
    download(by("record"),"reply.json",JSON.stringify(r,null,2),"application/json");
    by("seen").src=image(files["question.png"]);
    by("seen").alt=t("Question seen as glyphs","输入的问题字形");
    const order=r.plan.units.map(k=>labels[k][lang()]).join(" → ");
    const location=r.plan.location===0 ? t("By script","书体") :
        (r.plan.location>0 ? t("From top","从上数") : t("From bottom","从下数"))+" "+Math.abs(r.plan.location);
    setText("decision",[location,order,t("Output cells","输出字格")+" "+rsp.length].join("   ·   "));
}
async function putPage(f,example=false) {
    if(loading) return;
    source=null;
    loading=true;
    reset();
    try {
        if (example) {
            const res=await fetch("/leaf.png",{cache:"no-store"});
            if (!res.ok) throw Error(t("Example unavailable.","示例不可用。"));
            f=await res.blob();
        }
        const b64=await payload(f);
        const bmp=await decoded(image(b64,f.type));
        if(bmp.naturalWidth*bmp.naturalHeight>32_000_000)
            throw Error(t("Choose a page under 32 megapixels.","请使用不超过 3200 万像素的书页。"));
        upright=plane=bmp;
        source=b64;
        nameOfPage=example?t("Example · full scan","示例 · 整页扫描"):f.name;
    } catch(e){error=e.message;}
    finally{loading=false;refresh();}
}
function detach() {
    if (query.readOnly) query.value=originalText;
    query.readOnly=false;
    file.value="";
    reset();
}
function askExample(i) {
    detach();
    query.value=examples[i][lang()];
    query.focus();
}
async function ask(e) {
    e.preventDefault();
    if(loading) return;
    loading=true;
    reset();
    try {
        if(!source) throw Error(t("Choose a book page first.","请先选择书页。"));
        const f=file.files[0];
        let q;
        if(!f) {
            if(!query.value.trim()) throw Error(t("Enter a question first.","请输入问题。"));
            q={text:query.value};
        } else if(/\.json$/i.test(f.name)) {
            if (f.size>1<<20) throw Error(t("Token file too large.","词元文件过大。"));
            q={tokens:JSON.parse(await f.text())};
        } else q={[/\.eqg$/i.test(f.name)?"eqg":"image"]:await payload(f)};
        const res=await fetch("/page",{method:"POST",cache:"no-store",headers:{"Content-Type":"application/json"},
            body:JSON.stringify({op:"excerpt",source,question:q})});
        const result=await res.json();
        if(!res.ok || !result.record) throw Error(result.error || t("Cannot read page","无法读取书页"));
        plane=await decoded(image(result.files["page.png"]));
        chosen=result.record.pieces.length?0:-1;
        report=result;
    } catch(e) {error=e.message;}
    finally {
        loading=false;
        refresh();
        if(matchMedia("(max-width:740px)").matches) by("output").scrollIntoView({block:"nearest"});
    }
}
by("lang").onclick=()=>{
    const n=examples.findIndex(pair=>pair[lang()]===query.value);
    zh=!zh;
    if(n>=0&&!query.readOnly) query.value=examples[n][lang()];
    language();
};
document.querySelectorAll("[data-example]").forEach(btn=>btn.onclick=()=>askExample(Number(btn.dataset.example)));
scan.onchange=()=>{if(scan.files[0])putPage(scan.files[0]);scan.value="";};
by("example").onclick=()=>putPage(null,true);
for(const evt of ["dragover","dragleave","drop"])
    by("drop").addEventListener(evt,e=>{
        e.preventDefault();
        by("drop").classList.toggle("over",evt==="dragover");
        if(evt==="drop"&&e.dataTransfer.files.length) putPage(e.dataTransfer.files[0]);
    });
by("attachment").onclick=()=>file.files.length ? detach() : file.click();
file.onchange=()=>{
    if(file.files[0]) {
        if(!query.readOnly) originalText=query.value;
        query.readOnly=true;
        query.value=file.files[0].name;
        reset();
    } else detach();
};
document.querySelector("form").onsubmit=ask;
query.oninput=reset;
query.onkeydown=e=>{
    if(e.key==="Enter" && (e.metaKey||e.ctrlKey) && !e.isComposing) ask(e);
};
query.value=examples[0][lang()];
language();
if(args.get("example")==="1"&&!by("example").hidden) putPage(null,true);
