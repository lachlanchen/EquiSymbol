"""Compare the installed calculator to two independent complete sets of returned ink."""

from base64 import b64encode
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from .browser import ROOT, sha, unpack
from . import held
from research.number_questions import serve, study as s

LAUNCH = Path.home() / ".local/bin/ilm-glyphs"


def supply(root, stem, src):
    assert isinstance(src, (bytes, str))
    f = root / (stem + (".png" if isinstance(src, bytes) else ".txt"))
    f.write_bytes(src if isinstance(src, bytes) else src.encode())
    return f.name


def call(dest, op, page, queries):
    dest.mkdir(mode=0o700)
    flags = [
        str(LAUNCH),
        op,
        "--reader",
        "math",
        "--page-file",
        supply(dest, "paper", page),
        "--out",
        "readings",
    ]
    for i, q in enumerate(queries):
        flags += ["--question-file", supply(dest, f"q{i:03d}", q)]
    t = perf_counter()
    child = subprocess.run(
        flags, cwd=dest, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=150
    )
    elapsed = perf_counter() - t
    if child.returncode:
        raise AssertionError(("CLI stopped", child.returncode, sha(child.stderr)))
    root = dest / "readings"
    if op == "ask":
        assert len(queries) == 1
        paths = [root]
    else:
        log = json.loads((root / "index.json").read_bytes())
        assert log["reader"] == "math" and len(log["rows"]) == len(queries)
        paths = []
        for i, entry in enumerate(log["rows"], 1):
            assert not entry["history"] and entry["turn"] == i
            folder = root / f"{i:03d}"
            assert (
                sha(folder / "record.json") == entry["sha256"]
                and entry["record"] == f"{i:03d}/record.json"
            )
            paths.append(folder)
    out = []
    for path in paths:
        f = path / "record.json"
        rec = json.loads(f.read_bytes())
        assert rec["native"] and rec["reader"] == "math" and rec["release"] == s.STATE
        assert not rec["used_previous"] and not rec["offered_previous"]
        blobs = {}
        assert set(rec["files"]) == {v.name for v in path.iterdir() if v != f}
        for key, proof in rec["files"].items():
            assert Path(key).name == key
            data = (path / key).read_bytes()
            assert sha(data) == proof
            blobs[proof] = b64encode(data).decode("ascii")
        # Check every visible tile against the corresponding EQG cells.
        unpack(dict(**rec, blobs=blobs))
        for name, strip in rec["strips"].items():
            assert rec["files"][name + ".eqg"] == strip["packet"]
            assert rec["files"][name + ".png"] == strip["png"]
        out.append(rec)
    return out, dict(
        exit=child.returncode,
        s=elapsed,
        replies=len(out),
        files=sum(len(v["files"]) for v in out),
        marks=sum(v["strips"]["answer"]["marks"] for v in out),
        stdout=sha(child.stdout),
        stderr=sha(child.stderr),
    )


def original(tag, pin, tmp):
    assert tag.isalnum() and sha(ROOT / tag / "result.json") == pin
    browser = json.loads((ROOT / tag / "result.json").read_bytes())
    assert list(browser["math"]) == list(held.models.NUMERICAL_RECEIPTS)
    results = []
    for name, page, q, entry, item in held.numbers():
        assert page is not None and q is not None and not entry.get("error")
        (actual,), stats = call(tmp / name, "ask", page, [q])
        match = [v for v in browser["rows"] if v["example"] == name]
        assert len(match) == 2 and {v["phone"] for v in match} == {True, False}

        def spots(rows):
            return [(v["start"], v["stop"]) for v in rows]

        assert spots(actual["locations"]) == spots(
            entry["answers"]["ordinary"]["operands"]
        )
        assert actual["action"] == item["status"]
        for device in match:
            assert device["key"] == item["id_sha"] and device[
                "hash_page"
            ] == held.dw.c.digest(page)
            assert device["hash_question"] == held.dw.c.digest(q)
            assert device["answer"] == actual["files"]["answer.eqg"] == item["packet"]
            assert device["answer_png"] == actual["files"]["answer.png"]
            assert (
                device["answer_framed"]
                == actual["files"]["answer-framed.png"]
                == item["png"]
            )
        results.append(
            dict(
                example=name,
                view="image" if isinstance(page, bytes) else "text",
                **stats,
            )
        )
    assert len(results) == 4
    return results


def compare(panel, issued, view, tmp):
    with ZipFile(s.file(panel, "inputs.zip")) as z:
        i, p, inquiries = next(
            g for g in serve.groups(panel, view, z) if len(g[2]) >= 3
        )
    keys = [x["i"] for x, _ in inquiries[:3]]
    saved = {
        x["i"]: x["result"] for x in s.rows(issued, view + ".gz") if x["i"] in keys
    }
    assert len(saved) == 3
    for reverse in (False, True):
        sequence = inquiries[:3][:: (-1 if reverse else 1)]
        answers, stats = call(
            tmp / f"{view}-{reverse}", "read", p, [q for _, q in sequence]
        )
        gaps = []
        for (r, _), copy in zip(sequence, answers, strict=True):
            expected = saved[r["i"]]
            assert not expected["failure"]
            actual = {k: copy[k] for k in expected if k != "failure"}
            gap = serve.identical(dict(failure=None, **actual), expected)
            assert gap < 1e-6
            gaps.append(gap)
        yield dict(
            view=view,
            article=i,
            order=[r["i"] for r, _ in sequence],
            max_drift=max(gaps),
            **stats,
        )


def main(tag, pin, check):
    assert (
        __debug__ and LAUNCH.resolve(strict=True) == Path("tools/ilm-glyphs").resolve()
    )
    verify = s.signed("verification", check)
    scores = s.signed("result", verify["result"])
    outputs = s.signed("freeze", scores["freeze"])
    assert verify["verified"]
    # The earlier session comparison gates only the shared-page command.
    # The original independent calculator remains installed either way.
    shared = scores["serving"] and outputs["qualified"]
    assert isinstance(shared, bool)
    panel = s.signed("panel", outputs["panel"])
    t, b = s.start(
        "commands",
        Path(__file__),
        s.path("verification"),
        s.path("result"),
        s.path("freeze"),
        s.path("panel"),
        "research/visual_desk/browser.py",
        "research/visual_desk/held.py",
        "tools/ilm-glyphs",
        *(
            s.E / k
            for k in (
                "glyphs.py",
                "open_glyph_page.py",
                "day/workbook_models.py",
                "day/ask.py",
                "day/read.py",
            )
        ),
        *serve.dependencies(),
    )
    with TemporaryDirectory(dir=s.W) as folder:
        tmp = Path(folder)
        one = original(tag, pin, tmp)
        many = (
            [
                time
                for view in s.TYPES
                for time in compare(
                    panel, s.signed(view, outputs["views"][view]), view, tmp
                )
            ]
            if shared
            else []
        )
    s.finish(
        "commands",
        t,
        b,
        verified=True,
        prior=check,
        browser=pin,
        examples=one,
        series=many,
        shared_authorized=shared,
        original_qualified=outputs["qualified"],
        original_serving=scores["serving"],
        calls=len(one) + len(many),
        replies=sum(k["replies"] for k in one + many),
        files=sum(k["files"] for k in one + many),
        marks=sum(k["marks"] for k in one + many),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
