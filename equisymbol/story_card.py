"""Build an offline reading card from verified input and reply packets."""

from base64 import b64encode
from html import escape
from hashlib import sha256
from io import BytesIO
from PIL import Image

HEAD = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Story reader · EquiSymbol</title><style>
*{box-sizing:border-box}
body{margin:0;background:#f5f3ec;color:#192e34;font:16px/1.55 system-ui,sans-serif}
main,header,footer{width:min(1140px,94%);margin:auto}
header{display:flex;align-items:baseline;justify-content:space-between;gap:14px;
flex-wrap:wrap;border-bottom:2px solid;margin-top:1.2rem;padding:0 0 .65rem}
.tag,h2,button,summary{font:650 .86rem/1.4 system-ui,sans-serif}
.tag,h2{letter-spacing:.07em;text-transform:uppercase;color:#306366}
h1{font:normal clamp(1.9rem,4vw,2.6rem)/1.1 Georgia,serif;margin:0}
h2{margin:0 0 .9rem}
article,section{min-width:0}
main{display:grid;grid-template-columns:44fr 56fr;gap:clamp(16px,3vw,42px);align-items:start}
article{border-top:1px solid #c3c9bf;padding:1rem 0;margin:.7rem 0 0}
article:first-child{border:0} p{margin:.6rem 0;overflow-wrap:anywhere}
.sheet{overflow:auto;min-height:1rem;max-height:65vh;border:1px solid #d6d9d0;border-radius:6px;background:white}
svg{display:block;max-width:100%;height:auto}
.large svg{max-width:none}
.line{font:1.32rem/1.42 Georgia,serif;white-space:pre-wrap}
small,output,footer{color:#456266;font-size:.88rem}
output{display:block;padding:.65rem 0;min-height:2.4rem;font-variant-numeric:tabular-nums}
button,summary{cursor:pointer}
button{padding:.38rem .68rem;border-radius:1.1rem;border:1px solid #95aaa2;background:white;color:#1e4547}
button:hover,button[aria-pressed=true]{background:#184c50;color:white}
:focus-visible{outline:3px solid #aa572c;outline-offset:2px}
.picks{display:flex;gap:.42rem;flex-wrap:wrap;margin:.9rem 0}
.picks button{font-family:ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-width:100%}
details{margin:.85rem 0}summary{padding:.4rem 0;color:#31595b}
.proof{margin-top:.8rem}
svg rect{fill:#c98900;fill-opacity:.28;stroke-width:1;stroke:#bf7200;pointer-events:none}
#slices rect{opacity:0}#slices .active rect{opacity:1}
footer{padding:1rem 0 2rem;border-top:1px solid #bcc6bc}
@media(max-width:750px){main{display:block}.sheet{max-height:54vh}}
</style><header><h1>Story reader</h1><span class=tag>EquiSymbol &nbsp; / &nbsp; local copy</span></header>
<main><section>"""
TAIL = """</main><footer>Check the story before using an answer. The compact reader and writer share the same reading of the page.
Their agreement cannot establish accuracy. The saved trace includes coordinates and separate glyph packets for both inputs and each reply.</footer>
<script>
const one=(s)=>document.querySelector(s);
const actions=document.querySelectorAll('[data-strip]');
for (const b of actions) b.addEventListener('click',()=>{
 for(const a of actions) a.setAttribute('aria-pressed',String(a===b));
 for(const g of document.querySelectorAll('#slices g'))g.classList.toggle('active',g.id==='s'+b.dataset.strip);
 one('#detail').textContent=b.dataset.score;
});
if(actions.length) actions[0].click();
for(const b of document.querySelectorAll('[data-zoom]')) b.addEventListener('click',()=>{
 const active=document.getElementById(b.dataset.zoom).classList.toggle('large');
 b.setAttribute('aria-pressed',String(active));
 b.textContent=active?'Fit width':'Actual size';
});
</script></html>"""


def boxes(values):
    return "".join(
        f'<rect x="{x}" y="{t}" width="{r-x}" height="{b-t}"/>' for x, t, r, b in values
    )


def panel(files, key, packet, label, *, overlay="", id_="", zoom=False):
    raw = files[key + ".png"]
    if (
        packet["png"] != sha256(raw).hexdigest()
        or packet["packet"] != sha256(files[key + ".eqg"]).hexdigest()
    ):
        raise ValueError("The picture or strip changed")
    with Image.open(BytesIO(raw)) as im:
        w, h = im.size
        if im.format != "PNG":
            raise ValueError("Expected PNG")
    encoded = b64encode(raw).decode("ascii")
    action = (
        f'<button data-zoom="{id_}" aria-pressed="false">Actual size</button>'
        if zoom
        else ""
    )
    return (
        f'<div class="sheet" id="{id_}" tabindex="0"><svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{escape(label)}">'
        f'<image width="{w}" height="{h}" href="data:image/png;base64,{encoded}"/>{overlay}</svg></div>'
        + action
    )


def line(packet):
    return (
        "<p class=line>" + escape(packet["text"]) + "</p>"
        if packet["text"] is not None
        else "<p><small>One or more marks have no spelling. Inspect the original ink.</small></p>"
    )


def controls(result):
    for key, data in result.record["controls"].items():
        title = "Compact reader" if key == "root" else "Character writer"
        label = (
            (
                "Words chosen by the reader"
                if data.get("bank") is not None
                else "A selection from the story"
            )
            if key == "root"
            else "A second generated answer"
        )
        yield f"<article><h2>{title}</h2><p><small>{label}</small></p>"
        if data["proposed"]:
            yield panel(result.files, key, data["proposed"], title, id_=key)
            yield line(data["proposed"])
        else:
            yield "<p>No marks returned.</p>"
        if data["stop"] == "cap":
            yield "<strong>Length limit reached.</strong>"
        yield "</article>"


def render(result):
    record = result.record
    r = record["answer"]
    guided = record["mode"] == "mixed"
    doc = record["documents"]
    root = record["controls"]["root"]

    def view(key, title):
        obj = doc[key]
        spans = [i["site"] for i in root["trace"] if key == i["field"]]
        overlay = boxes([obj["input"]["boxes"][i] for i in spans])
        picture = panel(
            result.files, key, obj["input"], title, overlay=overlay, id_=key, zoom=True
        )
        projected = panel(
            result.files,
            key + "-proposed",
            obj["proposed"],
            title + " as read",
            id_=key + "read",
            zoom=True,
        )
        hint = (
            "<p><small>Gold marks show the compact reader’s selection. They do not explain the generated answer.</small></p>"
            if spans
            else ""
        )
        return (
            f"<article><h2>{title}</h2>{picture}{hint}<details><summary>How the model read it</summary>"
            + projected
            + line(obj["proposed"])
            + "</details></article>"
        )

    html = [HEAD, view("question", "Question"), "<article><h2>Generated answer</h2>"]
    if record["unknown"]:
        html.append(
            f'<p><strong>{record["unknown"]} unreadable input marks.</strong> Check both readings below the images.</p>'
        )
    if r["stop"] != "eos":
        html.append(
            "<p><strong>Length limit reached. This answer may be incomplete.</strong></p>"
        )
    p = r["proposed"]
    if p is None:
        html.append("<p>The writer returned no marks.</p>")
    else:
        marks = p["boxes"]
        text = p["text"]
        overlay = []
        buttons = []
        for i, t in enumerate(r["strips"]):
            j, k = t["start"], t["end"]
            if t["terminal"]:
                word = "Stop" if r["stop"] == "eos" else "Limit"
            else:
                overlay.append(f'<g id="s{i}">{boxes(marks[j:k])}</g>')
                word = text[j:k].replace(" ", "·")
            note = (
                f'Step {i+1} · action {t["action"]} · language {t["language_ln"]:.3f}'
            )
            if guided:
                note += (
                    f' · visual {t["guided_ln"]:.3f} · combined {t["mixture_ln"]:.3f}'
                )
            buttons.append(
                f'<button data-strip="{i}" data-score="{escape(note)}">{escape(word)}</button>'
            )
        html.extend(
            (
                panel(
                    result.files,
                    "answer",
                    p,
                    "Writer output",
                    id_="slices",
                    overlay="".join(overlay),
                ),
                line(p),
                "<details open><summary>Inspect the writing</summary><div class=picks>",
                *buttons,
                '</div><output id="detail" aria-live="polite"></output>',
                "<small>Choose a step to locate its marks. A dot indicates a space. Scores are natural log probabilities for that action. They measure the choice of words, not factual accuracy.</small></details>",
            )
        )
    mode = "Shared first mark" if guided else "Adapted language writer"
    html.extend(
        (
            f"<small>{mode} · Qwen3-VL-2B language weights with a story adapter · visual input from Lines and Root.</small></article>",
            *controls(result),
            "</section><section>",
            view("page", "Story"),
            "</section>",
            TAIL,
        )
    )
    return "".join(html).encode("utf-8")
