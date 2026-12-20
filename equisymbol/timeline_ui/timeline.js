"use strict";

const byId = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
let zh = params.get("lang") === "zh";
let attachment, output, active = 0, revision = 0, pages, recordURL;
const word = (en, cn) => zh ? cn : en;
const show = (id, ok) => { byId(id).hidden = !ok; };
const write = (id, text) => { byId(id).textContent = text; };
function element(tag, text) {
    const child = document.createElement(tag);
    child.textContent = text;
    return child;
}
function status(message) {
    write("status", message);
    show("status", message);
}
function reset() {
    revision++;
    active = 0;
    pages = output = null;
    show("result", false);
    if (recordURL) URL.revokeObjectURL(recordURL);
    recordURL = null;
    byId("ask").disabled = false;
    status("");
}
function setFile(file) {
    reset();
    if (attachment) URL.revokeObjectURL(byId("preview").src);
    attachment = file;
    const preview = file && file.type.startsWith("image/");
    if (preview) byId("preview").src = URL.createObjectURL(file);
    else byId("preview").removeAttribute("src");
    show("preview", preview);
    show("upload", file);
    write("filename", file ? file.name : "");
    byId("attach").value = "";
    byId("query").disabled = !!file;
    show("query", !file);
}
async function input() {
    const file = attachment;
    if (!file) return {text: byId("query").value};
    if (file.size > 4000000 || file.size < 1) {
        throw Error(word("Choose a nonempty file up to 4 MB.", "文件不能为空，最大为 4 MB。"));
    }
    if (/\.json$/i.test(file.name)) return {tokens: JSON.parse(await file.text())};
    const bytes = new Uint8Array(await file.arrayBuffer());
    let data = "";
    for (let k=0; k<bytes.length; k+=16384)
        data += String.fromCharCode(...bytes.subarray(k,k+16384));
    return {[/\.eqg$/i.test(file.name) ? "eqg" : "image"]: btoa(data)};
}
function asset(path) {
    if (!output.files[path]) return "";
    return "data:" + (path.endsWith(".png") ? "image/png" : "application/octet-stream")
        + ";base64," + output.files[path];
}
function link(id, path) {
    const href = asset(path);
    if (href) byId(id).href = href;
    else byId(id).removeAttribute("href");
    show(id, href);
}
function display(id, path) {
    const src = path && asset(path);
    if (src) byId(id).src = src;
    else byId(id).removeAttribute("src");
    show(id, src);
}
function draw(id, box) {
    const image = pages[id];
    if (!image) return;
    const canvas = byId(id);
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(image, 0, 0);
    if (box) {
        const [x, y, r, b] = box;
        ctx.strokeStyle = "#c34628";
        ctx.lineWidth = Math.max(1.5, canvas.width / 215);
        ctx.strokeRect(x, y, r-x, b-y);
    }
}
function select(index) {
    active = index;
    const picked = output.record.forms[active];
    show("detail", picked);
    draw("page", picked?.box);
    if (!picked) return;
    Array.from(byId("forms").children).forEach((button, k) => {
        button.setAttribute("aria-pressed", String(k === index));
    });
    write("stamp", picked.printed + " · " + picked.width + " × " + picked.height);
    display("caption", picked.files.caption);
    link("picture", picked.files.original);
    link("cell", picked.files.stream);
    const rows = picked.book.map(row => [
        row.collection, row.source, row.title, row.stage, row.field, row.id
    ].filter(Boolean).join(" · "));
    write("origin", [...new Set(rows)].join(" / ") || word("Row ", "页中第 ") + picked.row + word("", " 行"));
    write("scores", word("Include ", "入选 ") + (100/(1+Math.exp(-picked.values[0]))).toFixed(1) +
          word("% · order ", "% · 顺序 ") + picked.values[1].toFixed(2));
}
function render() {
    const {reply, forms, page, elapsed, requested} = output.record;
    const {photo, state} = reply;
    const recognized = photo.title || word("Unknown subject", "主题字未识别");
    const direction = photo.reverse ? word("Latest first", "从晚到早") : word("Earliest first", "从早到晚");
    write("direction", page ? page.title + " · " + direction : word("No entry opened", "未能打开书页"));
    const failures = {
        other: word("The reader did not detect a history request.", "模型没有识别出字形史问题。"),
        title_absent: word("The character was not found in this collection.", "图鉴中查不到这个字。"),
        incomplete_title: word("The character was only partially visible.", "主题字只露出一部分。"),
        unprintable: word("This entry could not be printed.", "该条目无法排印。")
    };
    write("note", page ?
        (forms.length ? forms.length + word(" drawings. Select one to inspect the source.", " 幅字形。选择一幅可查看出处。")
                      : word("The reader selected no drawings.", "模型未选取任何字形。"))
        : failures[state] || word("No clear subject. Try a sharper question.", "未找到清晰的主题字，请换一张清楚的提问图片。"));
    write("elapsed", Math.round(elapsed*1000) + " ms");
    link("strip", "answer.png"); link("save","answer.eqg");
    link("paper","question.eqg"); link("glyph","focus.eqg");
    link("pagefile","page.png"); display("crop","focus.png");
    show("source", page); show("forms", forms.length);
    draw("question", photo.point.box);
    write("head", recognized);
    write("route", (requested === "optical" ? word("Detected", "识别") : word("History selected", "指定字形史"))
          + " · " + (photo.task === "other" ? word("Other", "其他") : direction));
    byId("forms").replaceChildren();
    forms.forEach((item,k) => {
        const button = element("button","");
        button.className = "piece";
        button.type = "button";
        const image = new Image();
        image.alt = item.printed;
        image.src = asset(item.files.original);
        button.append(element("small", String(k+1).padStart(2,"0")), image, element("span", item.printed));
        button.onclick = () => select(k);
        byId("forms").append(button);
    });
    select(active);
    show("result",true);
}
async function submit(event) {
    event.preventDefault();
    reset();
    const ticket = revision;
    status(word("Reading the question…","正在读取问题…"));
    byId("ask").disabled = true;
    try {
        const question = await input();
        if (revision !== ticket) return;
        const res = await fetch("/page", {method:"POST", headers:{"Content-Type":"application/json"},
            body:JSON.stringify({op:"timeline", mode: byId("mode").value, question})});
        const data = await res.json();
        if (!res.ok) throw Error(data.error || String(res.status));
        const images = {};
        for (const key of ["question","page"]) {
            const value = data.files[key + ".png"];
            if (!value) continue;
            const image = new Image();
            image.src = "data:image/png;base64," + value;
            await image.decode();
            images[key] = image;
        }
        if (revision !== ticket) return;
        pages = images;
        output = data;
        recordURL = URL.createObjectURL(new Blob([JSON.stringify(data.record,null,2)],{type:"application/json"}));
        byId("record").href = recordURL;
        status("");
        render();
    } catch (e) {
        if (revision === ticket) {
            reset();
            status(word("Unable to read the question. ", "问题读取失败。") + String(e.message).slice(0,240));
        }
    } finally {
        if (revision === ticket) byId("ask").disabled = false;
    }
}
function language() {
    document.documentElement.lang = zh ? "zh-Hans" : "en";
    document.querySelectorAll("[data-word]").forEach(n => n.textContent=n.dataset.word.split("|")[+zh]);
    write("lang", word("中文", "English"));
    byId("query").placeholder = word("How did 水 change over time, starting with its earliest form?", "我想看看水字从早到晚的字形演变。");
    byId("query").setAttribute("aria-label",word("Question","问题"));
    byId("mode").setAttribute("aria-label",word("Operation","操作"));
    if (output) render();
}
function preset(late) {
    setFile(null);
    byId("query").value = late ? word("How did 火 change over time, starting with the most recent form?", "我想看看火字从晚到早的字形演变。") : byId("query").placeholder;
    byId("query").focus();
}
byId("composer").onsubmit = submit;
byId("choose").onclick = () => byId("attach").click();
byId("detach").onclick = () => {setFile(null); byId("query").focus();};
byId("query").oninput = reset;
byId("mode").onchange = reset;
byId("early").onclick = () => preset(false);
byId("late").onclick = () => preset(true);
byId("camera").onclick = async () => {
    reset();
    const ticket = revision;
    try {
        const res = await fetch("/timeline-example.jpg");
        if (!res.ok) throw Error(String(res.status));
        const blob = await res.blob();
        if (ticket === revision) setFile(new File([blob],"question.jpg",{type:"image/jpeg"}));
    } catch (e) { if (ticket === revision) status(String(e)); }
};
byId("attach").onchange = event => { if (event.target.files[0]) setFile(event.target.files[0]); };
byId("lang").onclick = () => { zh=!zh; language(); };
document.addEventListener("paste", event => {
    const file = event.clipboardData?.files[0];
    if (file) { event.preventDefault(); setFile(file); }
});
["dragover","dragleave","drop"].forEach(name => document.addEventListener(name,event => {
    event.preventDefault();
    byId("composer").classList.toggle("over",name==="dragover");
    if (name==="drop" && event.dataTransfer?.files[0]) setFile(event.dataTransfer.files[0]);
}));
language();
if (params.get("example")==="1") {
    preset(false);
    byId("composer").requestSubmit();
}
