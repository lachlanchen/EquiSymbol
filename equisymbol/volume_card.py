"""An offline, script-free view of one question and its page interventions."""

from html import escape

STYLE = """*{box-sizing:border-box}
:root{color-scheme:light;--ink:#183133;--quiet:#486367;--line:#cdd9d8;--deep:#145f58}
body{margin:0;background:#f5f6f1;color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:2rem clamp(1rem,4vw,3rem) 4rem}
header{border-top:3px solid var(--deep);padding-top:1rem}
.flag,small{display:block;font-size:.78rem;letter-spacing:.06em;color:var(--deep);font-weight:680}
h1,h2{font-family:Georgia,"Noto Serif",serif;margin:.35em 0;line-height:1.15;font-weight:500;overflow-wrap:anywhere}
h1{font-size:clamp(1.75rem,4vw,2.8rem)}h2{font-size:1.6rem}
p{margin:.55em 0;overflow-wrap:anywhere}a,summary{color:var(--deep);text-underline-offset:3px}
a{display:inline-block;padding:.28rem .1rem}a:focus,summary:focus{outline:2px dashed #854306}
.summary{font-size:.94rem;color:var(--quiet);max-width:77ch;margin-bottom:1.3em}
.answers{display:grid;gap:1.25rem;grid-template-columns:repeat(2,minmax(0,1fr));margin-top:1.3rem}
article,section{background:white;padding:1.3rem;border:1px solid var(--line);border-radius:.5rem}
section{margin-top:1.4rem}article{border-top:4px solid var(--deep)}
article+article{border-top-color:#be7a23}
figure{padding:0;margin:.8em 0 1.2em}
img{display:block;max-width:100%;height:auto}
figure>a:first-child{display:block;padding:0}figure img{border:1px solid #eff0ea}
figcaption,summary,.meta,td{font-size:.9rem}
summary{cursor:pointer;font-weight:620;padding:.5em 0}
.meta,figcaption{color:var(--quiet);overflow-wrap:anywhere}
.value{font-weight:620;font-size:1.2rem}
.miss{background:#fff0d2;color:#613c0e;padding:.75em;border-left:3px solid #9b5f24}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:left;vertical-align:top;border-bottom:1px solid var(--line);padding:.5em .4em}
th{font-size:.82rem}tr.mark{background:#eff5f4}
meter{width:clamp(32px,9vw,7rem);vertical-align:middle;accent-color:var(--deep)}
aside{margin:1rem 0;color:var(--quiet)}
@media(max-width:680px){.answers{grid-template-columns:1fr}meter{display:none}
article,section{padding:1rem}td,th{padding:.4em .15em;font-size:.84rem}}
@media print{body{background:white}main{padding:0}article,figure,tr{break-inside:avoid}a{color:inherit}}"""


def image(name, caption):
    return (
        f'<figure><a href="{name}.png"><img src="{name}.png" alt="{escape(caption)}"></a>'
        f"<figcaption>{escape(caption)}</figcaption></figure>"
    )


def link(name, label):
    return f'<a href="{name}.eqg" download>{label}</a>'


def where(unit, address):
    if address is None:
        return "No evidence left"
    if address["kind"] == "inventory":
        return "Learned reply"
    return f'{unit.title()} {address["unit"]} · region {address["region"]+1}'


def card(unit, record, title, series, prefix):
    out = f"<small>{series}</small><h2>{title}</h2>"
    if record is None:
        return (
            out
            + "<p>Removing this page left no readable fields. The reader returned no answer.</p>"
        )
    address = record["location"]
    out += f'<p class="meta">{where(unit,address)} · {record["probability"]:.2%} of answer mass</p>'
    quoted = address["kind"] == "quotation"
    raw, shown = record["answer"], record["proposal"]
    if raw.get("png"):
        caption = (
            "Original marks at the selected positions"
            if quoted
            else "Learned reply in glyphs"
        )
        out += image(prefix + "answer", caption)
    if record.get("inserted"):
        out += f'<p class="meta">Includes {len(record["inserted"])} estimated separators.</p>'
    if not quoted:
        out += '<p class="miss">This answer comes from the learned inventory. It has no source location.</p>'
    if raw["eqg"] != shown["eqg"] and shown.get("png"):
        out += image(prefix + "proposal", "The model’s reading of the marks")
    value = shown.get("text")
    out += "<small>Optional transcription</small>"
    out += (
        '<p class="value" dir="auto">' + escape(value) + "</p>"
        if value is not None
        else "<p>Some marks have no known spelling. Inspect the glyphs above.</p>"
    )
    out += link(prefix + "answer", "Answer stream")
    if raw["eqg"] != shown["eqg"]:
        out += " · " + link(prefix + "proposal", "Reading stream")
    if quoted:
        context = record["context"]
        out += "<details open><summary>See the source</summary>"
        if context.get("highlight"):
            out += image(prefix + "highlight", "Selected positions in the field")
        elif context.get("png"):
            out += image(prefix + "context", "Reading field")
        else:
            out += "<p>The reading field is too large for a single plate.</p>"
        if record.get("overview"):
            out += image(prefix + "overview", "Field on the original page")
        out += link(prefix + "context", "Field reading stream") + "</details>"
    return out


def render(result):
    unit = result["unit"]
    effects = result["effects"]
    q = result["inquiry"]
    heading = q["text"] or "Read the pictured question"
    n = len(effects)
    skipped = len(result["unreadable"])
    empty = len(result["no_readings"])
    description = (
        f'{n:,} readable {unit}{"s" if n!=1 else ""} · {result["regions"]:,} regions · '
        f'{result["marks"]:,} marks · {result["full"]["windows"]:,} reading windows'
    )
    pieces = [
        '<!DOCTYPE html><html lang="en"><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'\">",
        "<title>Visual reading · EquiSymbol</title><style>",
        STYLE,
        '</style><main><header><span class="flag">EQUISYMBOL &nbsp; / &nbsp; VISUAL READING</span>',
        '<h1 dir="auto">',
        escape(heading),
        '</h1><p class="summary">',
        description,
        " · Experimental whole-document reader</p>",
    ]
    if q.get("png") and q.get("photo"):
        pieces.append(image("question", "Question as supplied"))
    if skipped or empty:
        pieces.append(
            f'<p class="miss">{skipped} unreadable regions. Pages with no readable region number {empty}. Check reading.json for the affected locations.</p>'
        )
    pieces.extend(
        [
            link("question", "Question stream"),
            " · ",
            '<a href="reading.json">Full record</a></header>',
            '<div class="answers"><article>',
            card(unit, result["full"], "All readable fields", "01 / ORIGINAL", ""),
            "</article><article>",
            card(
                unit,
                result["after"],
                f'Without {unit} {result["removed"]}',
                "02 / PAGE REMOVAL",
                "after-",
            ),
            "</article></div><aside>These percentages show how the reader divided its votes. Check every answer against the page. A large share can accompany a mistaken reading.</aside>",
        ]
    )
    if "match" in result:
        pieces.extend(
            [
                "<section><details><summary>Compare with a single retrieved field</summary>",
                card(
                    unit, result["match"], "Best matching field", "03 / MATCH", "match-"
                ),
                "</details></section>",
            ]
        )
    pieces.extend(
        [
            "<section><h2>What changes when evidence is removed?</h2>",
            '<p class="summary">Each row removes one unit from the original reading. The other fields stay fixed. A different source location counts as a change even when the wording stays the same.</p>',
            '<p class="summary">The quotation share covers all passages on that unit before deletion. The learned inventory has ',
            f'{result["full"]["inventory_mass"]:.2%} of the total.</p>',
            f"<table><thead><tr><th>{unit.title()} removed</th><th>Quote share</th><th>New location</th><th>Changed</th></tr></thead><tbody>",
        ]
    )
    for entry in effects:
        mark = ' class="mark"' if entry["unit"] == result["removed"] else ""
        change = {None: "—", True: "Yes", False: "No"}[entry["changed"]]
        p = entry["quotation_mass"]
        pieces.append(
            f'<tr{mark}><td>{entry["unit"]}</td><td><meter min="0" max="1" value="{p}"></meter> {p:.2%}</td>'
            f'<td>{where(unit,entry["location"])}</td><td>{change}</td></tr>'
        )
    pieces.append("</tbody></table></section></main></html>")
    return "".join(pieces).encode("utf8")
