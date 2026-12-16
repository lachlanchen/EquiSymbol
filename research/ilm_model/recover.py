"""Recover the terminal checkpoint, then a locally taught one, from offline editions."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import sys

from research.ilm_model import delivery as d, return_ink as local
from research.glyph_law.student.browser.reader import verify as lines

HERE = d.PUBLIC / "recover"
PLAN = "0ba0367778263fa4daca8957426b311cb4dcb1818d330a696a3a8d79c3918e5f"
MODE = local.MODE.replace("equisymbol.revise", "equisymbol.recover").replace("revise.py", "recover.py")
PREDICT = (
    MODE.split("api.main()")[0]
    + r"""
import json, torch
from PIL import Image
from equisymbol.continuation import History,Folio,Glyph
from equisymbol.model import Model

torch.set_num_threads(1)

def ask(path):
    p=Model.load(path,sys.argv[3])
    inventory=p.inventory()
    assert inventory['checkpoint']==sys.argv[3]
    assert inventory['camera']==908352 and inventory["writer"]==4107678
    glyph=Image.new("L",(25,23),255)
    for i in range(3,18):
        glyph.putpixel((i,i+1),0)
        glyph.putpixel((12,i+1),0)
    sign=Glyph.from_image(glyph)
    cases=[]
    for prompt in [("Translate into English.\n春天来了。",),("Repeat this sign.\n",Folio((sign,)))]:
        answer=p(*prompt,pictures_only=True,maximum=32)
        h=History.from_reply(answer.reply)
        cases.append(dict(input=answer.question.working.fingerprint, history=h.boundaries,
            ink=h.visual.fingerprint, stop=answer.reply.stop))
    return dict(inventory=inventory,cases=cases)

expected=ask(sys.argv[1])
assert expected==ask(sys.argv[2])
print(json.dumps(expected))
"""
)


def run(folder, name, doc, before, digest, pin):
    assert d.sha(doc) == digest and d.sha(before) == pin
    dest = folder / (name + ".safetensors")
    report, seconds = d.old.invoke(
        [
            "-c",
            MODE,
            str(doc.resolve()),
            "--document-sha256",
            digest,
            "--writer-sha256",
            pin,
            "--output",
            str(dest),
        ],
        folder,
    )
    received = json.loads(report)
    assert received["document"] == digest and d.sha(dest) == received["writer_sha256"] == pin
    assert dest.read_bytes() == before.read_bytes()
    rows, t = d.old.invoke(["-c", PREDICT, str(before.resolve()), str(dest.resolve()), pin], folder)
    assert d.sha(doc) == digest and d.sha(before) == pin
    return dict(recovery=received, comparison=json.loads(rows), seconds=seconds, replay_seconds=t)


def main(install, web, updated, reader):
    t = perf_counter()
    c = d.old.src.bounds(8, False)
    dest = HERE / "result.json"
    if not __debug__ or d.sha(HERE / "protocol.md") != PLAN or dest.exists():
        raise RuntimeError("Preserve the registered check")
    release = d.authenticated(d.PUBLIC / "result.json", install)
    page = d.authenticated(local.v.PUB / "result.json", web)
    change = d.authenticated(local.HERE / "result.json", updated)
    derivative = d.authenticated(lines.REPORT, reader)
    assert web == change["browser"] == derivative["base"] and change["install"] == install
    spec = page["package"]
    plain = local.v.emit.engine.LOCAL / "guided" / "writer.safetensors"
    guided = release["checks"]["guided"]
    after = d.LOCAL / "results/guided/export/writer.safetensors"
    pin = guided["inventory"]["checkpoint"]
    recent = guided["raw_files"]["export/writer.safetensors"]
    assert pin == spec["model"]["sha256"] and pin != recent
    with TemporaryDirectory(dir="/tmp") as tmp:
        root = Path(tmp)
        local.install(release, root)
        doc, _, _, info = local.pack(root, "local", spec["html_sha256"], after, recent)
        assert info["report"] == change["updated"]["report"]
        results = {
            "guided": run(root, "original", local.v.ART, plain, spec["html_sha256"], pin),
            "local": run(root, "modified", doc, after, info["report"]["html_sha256"], recent),
            "lines": run(
                root, "photograph", lines.BROWSER, plain, derivative["package"]["html_sha256"], pin
            ),
        }
        assert results["guided"]["comparison"] == results["lines"]["comparison"]
    cost = d.receipt(c, t)
    assert cost["seconds"] < 3600 and not cost["swap_bytes"]
    hashes = {
        str(path): d.sha(path)
        for path in (
            Path(__file__).relative_to(Path.cwd()),
            "equisymbol/recover.py",
            "equisymbol/revise.py",
            "research/ilm_model/return_ink.py",
        )
    }
    d.write(
        dest,
        dict(
            protocol=PLAN,
            install=install,
            browser=web,
            update=updated,
            lines=reader,
            code=hashes,
            wheel=release["inventory"]["digest"],
            checks=results,
            cost=cost,
        ),
    )
    print("terminal", d.sha(dest), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
