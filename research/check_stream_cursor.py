"""Check a real cursor insertion from DOM file events through the writer's image stream."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter
from urllib.request import urlopen

from radial import stream_canvas_desk as chunks, stream_written_desk as desk
from radial.stream_folio import Folio, png
from research import check_stream_writer_browser as page, check_stream_spliced_input as offline
from research import check_stream_printed_fill as print_check
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

PUB = offline.PUB
FILE = PUB / "browser.json"
CODE = tuple(
    dict.fromkeys([*page.CODE, *offline.CODE, "research/check_stream_cursor.py", print_check.FILES[0]])
)
PRINT = Path(".local/stream-v1/open-print/interface/page.png")
PIN = "78fcf464e68a51a7ad044b6e6f7a88b903db46e384acc60cbcbfd31b94288da5"


def exercise(p, url, folder, live, joint):
    errors = []
    requests = []
    phases = {}
    opaque = print_check.marks()
    raw = png(opaque.original())
    single = Folio((opaque,))
    trial = page.trial
    p.add_init_script(trial.ui.HOOK)
    p.on("pageerror", lambda s: errors.append(str(s)))

    def inspect(req):
        if req.url == url + "/api/glyph" and req.method == "POST":
            requests.append(req.post_data_json)

    p.on("request", inspect)
    p.set_default_timeout(25000)

    def wait(test="true"):
        trial.until(p, "!working && (" + test + ")")
        assert not errors, errors

    def snap(name):
        trial.snap(p, folder, name)

    def edit(target, left, right=None, nth=0):
        if right is None:
            right = left
        field = p.locator(target).nth(nth)
        field.focus()
        field.evaluate("(el,ij)=>el.setSelectionRange(...ij)", [left, right])

    def insert(key, blob, source="file", slot="q", mime="image/png", where=0):
        name = key if "." in key else key + ".png"
        if source == "file":
            with p.expect_file_chooser() as pending:
                p.locator("#" + slot + "Insert").click()
            pending.value.set_files(dict(name=name, mimeType=mime, buffer=blob))
        else:
            event = "paste" if source == "paste" else "drop"
            field = (
                p.locator(f"#{slot}Runs textarea").nth(where) if where >= 0 else p.locator("#" + slot)
            )
            field.evaluate(
                """(node,args)=>{
              const [event,name,data]=args, dt=new DataTransfer();
              dt.items.add(new File([Uint8Array.from(atob(data),ch=>ch.charCodeAt(0))],name,{type:'image/png'}));
              const e=event==='paste' ? new ClipboardEvent(event, {clipboardData:dt,cancelable:true}) :
                     new DragEvent(event,{dataTransfer:dt,cancelable:true});
              if (node.dispatchEvent(e)) throw Error('Image insertion ignored');
            }""",
                [event, name, chunks.data(blob)],
            )
        wait()

    def type_(s):
        return joint.alphabet.spelling.render(s.encode()).strip_labels()

    def check(expected, slot="q"):
        trial.until(p, "!!page." + slot)
        got = p.evaluate("page." + slot)
        assert offline.validate(got) == expected
        return got["surface"]

    def select(mode):
        panel = p.locator("details:has(#format)")
        if not panel.evaluate("e=>e.open"):
            panel.locator("summary").click()
        p.locator("#format").select_option(mode)

    def send(query, evidence):
        count = len(requests)
        p.locator("#write").click()
        wait("response!==undefined")
        req = [r for r in requests[count:] if r.get("step") == "write"]
        assert len(req) == 1
        w = req[0]
        assert set(w) == {
            "op",
            "step",
            "question",
            "passage",
            "prefix",
            "illustrated",
            "library",
            "limit",
        }
        assert chunks.receive(w["question"]) == query
        assert chunks.receive(w["passage"]) == evidence
        assert not w["prefix"]["png"] and not w["prefix"]["events"] and w["library"] == "off"
        base = p.evaluate("response")
        assert base["asked"] == query.fingerprint and base["source"] == evidence.fingerprint
        assert base["release"] == desk.RELEASE and not any(k in base for k in ("text", "names"))
        result = desk.flatten(desk.unlabelled(p.evaluate("packet()")))
        assert result.fingerprint == base["page"]["surface"]
        return base, result

    def reset():
        p.locator("#clear").click()
        wait("!page.q&&!page.s&&!runs.q.length&&!runs.s.length&&el('q').value===''&&el('s').value===''")

    for lang, w, h in [("zh", 1360, 1000), ("en", 390, 844)]:
        p.set_viewport_size(dict(width=w, height=h))
        p.goto(url + "/write?lang=" + lang + "&example=qa", wait_until="load")
        wait("page.q&&page.s")
        assert p.evaluate("shapeMode()") == "type"
        assert p.evaluate("el('format').value") == "photo"
        reset()
        if not live:
            p.locator("#steps").select_option("24")
        left, right = ("字形", "的来历？") if lang == "zh" else ("What does ", " mean?")
        revised, tail = ("图中", "像什么？") if lang == "zh" else ("Which sign is ", " on the page?")
        question = p.locator("#q")
        aft = p.locator("#qRuns textarea")
        question.fill(left + "@" + right)
        edit("#q", len(left), len(left) + 1)
        select("drawing")
        insert("ink", raw)
        wait("runs.q.length===1 && page.q")
        assert question.input_value() == left and aft.first.input_value() == right
        one = Folio((*type_(left).cells, opaque, *type_(right).cells))
        check(one)
        question.fill(revised)
        aft.first.fill(tail)
        wait("page.q")
        edited = Folio((*type_(revised).cells, opaque, *type_(tail).cells))
        check(edited)
        edit("#qRuns textarea", 0)
        insert("pasted", raw, "paste")
        wait("runs.q.length===2 && page.q")
        assert aft.first.input_value() == "" and aft.nth(1).input_value() == tail
        two = Folio((*type_(revised).cells, opaque, opaque, *type_(tail).cells))
        check(two)
        snap(lang + "_adjacent")
        p.locator("#qRuns .attached button").first.click()
        wait("runs.q.length===1 && page.q")
        check(edited)
        select("frames")
        edit("#qRuns textarea", 0)
        insert("broken", b"unframed")
        wait("el('notice').textContent.length>0")
        check(edited)
        assert aft.count() == 1
        insert("nested", single.framed(), "drop")
        wait("runs.q.length===2 && page.q")
        check(two)
        p.locator("#qRuns .attached button").last.click()
        wait("runs.q.length===1 && page.q")
        check(edited)
        p.locator("#source").select_option("passage")
        panel = p.locator("#s")
        start, end = ("原文", "。") if lang == "zh" else ("The image reads ", ".")
        panel.fill(start + end)
        edit("#s", len(start))
        if live:
            select("photo")
            insert("page", PRINT.read_bytes(), slot="s")
        else:
            insert("small", single.framed(), slot="s")
        wait("runs.s.length===1 && page.s && page.q")
        photo = offline.validate(p.evaluate("runs.s[0].page"))
        evidence = Folio((*type_(start).cells, *photo.cells, *type_(end).cells))
        check(evidence, "s")
        snap(lang + "_question")
        base, answer = send(edited, evidence)
        snap(lang + "_response")

        files = {}
        if len(answer):
            path = folder / (lang + "_ink.png")
            path.write_bytes(answer.framed())
            assert Folio.read(path.read_bytes()) == answer
            files["png"] = sha(path)
            packet = trial.take(p, lambda: p.locator("#eqg").click())
            wait()
            files["eqg"] = sha256(packet).hexdigest()
            assert joint.read(trial.canvas.loads(packet, joint)).cells.strip_labels() == answer
        phases[lang] = dict(
            initial=one.fingerprint,
            edited=edited.fingerprint,
            double=two.fingerprint,
            question=base["asked"],
            source=base["source"],
            source_cells=len(evidence),
            photo=photo.fingerprint,
            photo_cells=len(photo),
            answer=answer.fingerprint,
            characters=len(answer),
            steps=len(base["trace"]),
            stop=base["end"],
            time=base["seconds"],
            files=files,
            raw=opaque.digest,
        )
        reset()
        if len(answer):
            question.fill(left + right)
            edit("#q", len(left))
            insert("earlier.eqg", packet, mime="application/octet-stream")
            wait("page.q&&runs.q.length===1")
            again = Folio((*type_(left).cells, *answer.cells, *type_(right).cells))
            check(again)
            phases[lang]["reopened"] = again.fingerprint
        reset()
        # A typed replacement character has no relation to any previous picture.
        question.fill("A\ufffcB")
        wait("page.q")
        check(type_("A\ufffcB"))
        assert p.evaluate("runs.q.length===0")
        reset()
    assert not errors
    return dict(cases=phases, requests=len(requests), file_errors_checked=2)


def main(mode):
    t = perf_counter()
    cg = cpu()
    if mode not in ("fixture", "live"):
        raise ValueError(mode)
    live = mode == "live"
    directory = page.LOCAL / ("cursor-" + mode)
    directory.mkdir(parents=True, exist_ok=True)
    code = {p: sha(p) for p in CODE}
    if live:
        assert not FILE.exists() and sha(PRINT) == PIN and desk.RELEASE
        assert read(offline.OUT)["release"] == offline.latest.DECISION
        assert sha(PUB / "design.md") == offline.PROTOCOL and sha(page.REPORT)
    _, joint = page.trial.language()
    with page.serve(joint, live) as url:
        for endpoint in ("/write", "/write.js", "/write.css"):
            with urlopen(url + endpoint, timeout=5) as f:
                assert f.read() == page.trial.desk.UI[endpoint][1].read_bytes()
        with page.trial.background() as p:
            observed = exercise(p, url, directory, live, joint)
    print(mode, observed["requests"], flush=True)
    assert code == {p: sha(p) for p in CODE}
    if live:
        cost = receipt(cg, t)
        assert not cost["swap_bytes"] and cost["seconds"] < 1800
        write(
            FILE,
            dict(
                protocol=offline.PROTOCOL,
                release=desk.RELEASE,
                earlier=sha(page.REPORT),
                capture=sha(offline.OUT),
                printed=PIN,
                verified=observed,
                files=code,
                screenshots={p.name: sha(p) for p in sorted(directory.glob("*.png"))},
                cost=cost,
            ),
        )
        print(sha(FILE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
