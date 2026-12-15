"""Return from working question strips to the original camera image. Reuse no answers."""

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import subprocess
import sys
from PIL import Image
from io import BytesIO

from equisymbol.edition import Edition
from equisymbol.library import Dictionary
from research import read_ilm_screens as emit
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from radial.stream_ink_sheet import unpack

PLAN = "b0bc80f130f38f541aa83dcf9f35c249b7a40d8d783fdc0a5c9470906e425017"
NOTE = emit.data.PUBLIC / "replay.json"
RUNNER = """
import resource,runpy,json
runpy.run_module("equisymbol.edition",run_name="__main__")
print(json.dumps([resource.getrusage(kind).ru_maxrss for kind in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]))
"""


def verify_ink(png, crop, detail):
    im = Image.open(BytesIO(png)).convert("RGBA")
    boxes = detail["boxes"]
    assert len(boxes) == len(crop) and crop.fingerprint == detail["original"]
    for g, b in zip(crop.cells, boxes, strict=True):
        assert im.crop(b).tobytes() == g.rgba


def fresh(item, png, match):
    with TemporaryDirectory() as td:
        root = Path(td)
        img = root / "page.png"
        img.write_bytes(png)
        output = root / "reply"
        cmd = [
            sys.executable,
            "-c",
            RUNNER,
            "--dictionary",
            str(emit.DIR),
            "--locate-only",
            "--output",
            str(output),
            "--image",
            str(img),
        ]
        if match:
            cmd += ["--match"]
        t = perf_counter()
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        dt = perf_counter() - t
        arm = "working" if match else "raw"
        page = item["page"]
        expected = page.get("phase", {}).get(arm)
        if run.returncode:
            if not expected or expected.get("status") == "too_long":
                return dict(seconds=dt, rejected=True)
            raise RuntimeError(run.stderr[-1000:])
        assert expected and expected["status"] in ("found", "missing")
        rss = json.loads(run.stdout.splitlines()[-1])
        info = read(output / "result.json")
        assert all(sha(output / k) == h for k, h in info["files"].items())
        ref = info["subject"]
        assert ref == expected["reference"] and expected["page"] == (info["page"] or {}).get("visual")
        title = unpack((output / "title.html").read_bytes())
        assert title.fingerprint == ref["title"]
        assert unpack((output / "question.html").read_bytes()).fingerprint == ref["question"]
        if match:
            cam = info["camera"]
            assert cam["source"] == page["phase"]["raw"]["ink"] and cam["working"] == expected["ink"]
            assert [z["box"] for z in cam["positions"]] == expected["boxes"]
            assert unpack((output / "observed.html").read_bytes()).fingerprint == cam["source"]
            crop = unpack((output / "crop.html").read_bytes())
        else:
            crop = title
        verify_ink(png, crop, expected)
        return dict(
            rejected=False,
            seconds=dt,
            peak_python_kib=rss[0],
            peak_child_kib=rss[1],
            status=info["status"],
            stream=crop.fingerprint,
            title=title.fingerprint,
            files=info["files"],
        )


def warm(desk, item, png, match):
    expected = item["page"].get("phase", {}).get("working" if match else "raw")
    t = perf_counter()
    try:
        a = desk.open(png, match=match)
        observed = a.observed
    except ValueError:
        if not expected or expected["status"] == "too_long":
            return {"seconds": perf_counter() - t, "rejected": True}
        raise
    seconds = perf_counter() - t
    ref = a.visit.reference
    assert ref.record() == expected["reference"] and observed.fingerprint == expected["original"]
    assert (a.visit.entry.identity if a.visit.entry else None) == expected["entry"]
    verify_ink(png, observed, expected)
    return dict(
        seconds=seconds, rejected=False, stream=observed.fingerprint, title=ref.title.fingerprint
    )


def main(pin):
    t = perf_counter()
    cg = cpu()
    assert not NOTE.exists() and sha(NOTE.parent / "diagnostic.md") == PLAN
    reg = read(emit.SEAL)
    rows = emit.authenticated(pin)
    picked = []
    for r, (_, face, d, png) in zip(rows, emit.data.sources(reg["bindings"]["source"]), strict=True):
        assert d == r["src"] and face == r["face"]
        if r["example"] in (0, 2):
            picked.append((r, png))
        if len(picked) == 4:
            break
    assert [r["language"] for r, png in picked] == [0, 0, 1, 1]
    spec = [(r, png, m) for r, png in picked for m in (False, True)]
    calls = []
    for r, png, m in spec:
        item = fresh(r, png, m)
        calls.append(
            dict(source=r["src"], example=r["example"], face=r["face"], match=m, cold=item, warm=[])
        )
        print("checked", r["example"], r["face"], m, item["seconds"], flush=True)
    start = perf_counter()
    with Dictionary(emit.DIR) as dictionary:
        desk = Edition(dictionary)
        restore = perf_counter() - start
        start = perf_counter()
        assert desk.optics.index.vector_bytes == reg["vector_bytes"]
        extra = perf_counter() - start
        for p in range(5):
            for i in range(8) if p % 2 == 0 else reversed(range(8)):
                v = warm(desk, *spec[i])
                call = calls[i]
                assert all(v[k] == call["cold"][k] for k in v if k != "seconds")
                call["warm"].append(v["seconds"])
    for x in calls:
        x["median"] = median(x["warm"])
    cost = receipt(cg, t)
    assert cost["seconds"] < 2700 and cost["swap_bytes"] == 0
    write(
        NOTE,
        dict(
            freeze=pin,
            plan=PLAN,
            code={
                f: sha(f)
                for f in (
                    "research/replay_ilm_screens.py",
                    "equisymbol/consult.py",
                    "equisymbol/edition.py",
                )
            },
            restore=restore,
            extra=extra,
            calls=calls,
            cost=cost,
        ),
    )
    print("verified", sha(NOTE), cost, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
