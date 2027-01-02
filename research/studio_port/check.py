"""Run the private installation without mounting the research trees."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from research.ink_span.study import energy
from research.named_drawings.study import money
from research.visual_dialogue import common as c
from tools import glyph_port as kit
from . import clean

A = c.BASE / "studio-port"
R = Path("research/studio_port")
PLAN = "17d4c0f9c80593b0e06e6bdbb5004190c84e9cac5f526eee8754f5e0907dcfc9"
VERSION = "62f2b06d72db87e4ccba6ccfbec1d0752deeab48df549f99a04befe4cd42a6e8"
EXAMPLES = [
    ("answer-runs", "desktop-missing-source.eqr"),
    ("answer-runs", "desktop-missing-question.eqr"),
    ("phrase-ink", "desktop-source.eqr"),
    ("letter-parts", "de-0.png"),
    ("letter-parts", "de-query.png"),
    ("local-glyphs", "desktop-double-source.eqr"),
]


def closures(version, expected):
    rec = kit.verify(clean.ROOT, external=False, expected=expected)
    assert rec == kit.verify(external=False, expected=expected)
    files = [*version["files"], str(kit.MANIFEST)]
    assert all((kit.ROOT / k).samefile(clean.ROOT / k) for k in files)
    assert sorted(files) == sorted(
        p.relative_to(clean.ROOT).as_posix()
        for p in clean.ROOT.rglob("*")
        if p.is_file()
    )
    private = [k for k in files if k.startswith(".local/")]
    weights = [k for k in files if k.endswith(".safetensors")]
    assert len(private) == 13 and len(weights) == 7

    def total(names):
        return sum(version["files"][k][0] for k in names)

    costs = dict(
        base=sum(v[0] for v in version["base"].values()),
        fonts=sum(v[0] for v in version["fonts"].values()),
        inventory=kit.MANIFEST.stat().st_size,
        private=total(private),
        weights=total(weights),
        program=total([k for k in files if k.endswith((".py", ".js", ".cjs", ".css"))]),
    )
    return dict(verified=rec, bytes=costs, linked=len(files))


def compare(data, cases, base):
    seen = 0
    for name, v in base["ordinary"].items():
        if name not in cases:
            continue
        r = cases[name]
        for entry in ("source", "question", "answer", "citation"):
            if entry not in v:
                continue
            a = v[entry]
            b = r["reply" if entry == "answer" else entry]
            assert bool(a) == bool(b), (name, entry)
            if a:
                assert a["sha"] == b["sha"] and a["cells"] == b["cells"], (name, entry)
                seen += 1
    assert seen >= 24 and cases["missing"]["status"] == "declined"
    for k in ("ids", "paired", "return"):
        assert (
            cases[k]["steps"] == cases["notice0"]["steps"]
            and cases[k]["bounds"] == cases["notice0"]["bounds"]
        )
    for j, v in enumerate(base["signs"]["north"]):
        dy = cases["historical" + str(j)]
        assert dy["steps"] == v["action"] and dy["stop"] == v["stop"]
        assert dy["source"]["sha"] == v["page"]
        for col, key in (("reply", "ink"), ("citation", "crop")):
            assert (dy[col]["sha"] if dy[col] else None) == v[key]
            seen += bool(dy[col])
    for k in ("columns", "drawn"):
        for field, name in [
            ("source", "source"),
            ("reply", "answer"),
            ("citation", "citation"),
        ]:
            key = ("sample-" if k == "columns" else "type-north-0-") + name + ".eqr"
            if key in base["assets"]:
                assert cases[k][field]["sha"] == base["assets"][key], (k, field)
                seen += 1
            else:
                assert k == "drawn" and not cases[k]["reply"]
        if k == "drawn":
            assert cases[k]["steps"] == cases["historical0"]["steps"]
    assert cases["reread"]["reply"] == cases["translation"]["reply"]
    assert cases["reused"]["reply"] == cases["columns"]["reply"]
    assert len(cases) == 15 and data["interfaces"] == ["lo"] and data["static"] == 4
    return seen


def fresh(work, base):
    program = ["/model/tools/glyph_port.py"]
    calls = {}

    def run(label, args, gpu):
        start = perf_counter()
        raw = clean.run(program + args, work, timeout=600, gpu=gpu)
        calls[label] = dict(seconds=perf_counter() - start)
        return json.loads(raw)

    validation = run("check", ["check", VERSION], True)
    assert validation["external_checked"] and validation["sha256"] == VERSION
    # Deliberately withhold the translation adapter inside a temporary mount.
    # No modification takes place on disk.
    bad = work / "absent"
    bad.write_bytes(b"")
    adapter = "/model/.local/stream-v1/phrase-ink/residual.safetensors"
    blocked = clean.isolated(clean.ROOT, work, gpu=True)
    blocked[blocked.index("--") : blocked.index("--")] = [
        "--ro-bind",
        str(bad),
        adapter,
    ]
    test = subprocess.run(
        blocked + program + ["check", VERSION],
        capture_output=True,
        text=True,
        timeout=200,
    )
    assert (
        test.returncode == 2
        and "Missing or changed application file" in test.stderr
        and "phrase-ink/residual.safetensors" in test.stderr
    )
    print("checked", validation, flush=True)
    original = "/model/evidence/stream-v1/pictured-reading/examples/columns.png"
    out = run(
        "columns",
        [
            "run",
            "--file",
            original,
            "--question",
            "Where does the afternoon tour start?",
            "--layout",
            "columns",
            "--out",
            "first",
        ],
        True,
    )
    o = out["trace"]
    assert o["bounds"] == base["web"]["displays"]["desktop"]["bounds"]
    for left, right in (
        ("answer", "answer"),
        ("citation", "citation"),
        ("input", "source"),
        ("question", "question"),
    ):
        pin = base["assets"]["sample-" + right + ".eqr"]
        c.check(work / "first" / left / "reading.eqr", pin)
    calls["columns"].update(
        bounds=o["bounds"],
        choices=[v["action"] for v in o["writing"]["steps"]],
        answer=o["reply_sha256"],
        citation=o["citation_sha256"],
    )
    raw = run(
        "reopen", ["run", "--file", "first/answer/reading.eqr", "--out", "again"], False
    )
    expected = base["assets"]["sample-answer.eqr"]
    c.check(work / "again/input/reading.eqr", expected)
    assert raw["trace"]["input_sha256"] == expected
    calls["reopen"]["source"] = expected
    return dict(check=validation, missing_refused=True, commands=calls)


def main(pin):
    t = c.start()
    assert int(c.cost(t)["memory.max"]) <= 14 << 30 and not (A / "check.json").exists()
    os.umask(0o077)
    st = c.BASE / "studio-ink/trial.json"
    base = c.read(st, pin)
    assert base["verified"]
    source = []
    binding = [
        c.check(A / "protocol.md", PLAN),
        c.check(kit.MANIFEST, VERSION),
        st,
        *sorted(R.glob("*.py")),
        "tests/test_studio_port.py",
    ]
    for group, file in EXAMPLES:
        prev = c.BASE / group / "browser.json"
        d = c.read(prev, base["bindings"][str(prev)])
        source.append(
            c.check(
                c.BASE / group / "examples" / file,
                d.get("assets", d.get("payload"))[file],
            )
        )
        binding.append(prev)
    bound = c.pins([*binding, *source])
    v, ver = kit.manifest()
    assert ver == VERSION
    counts = closures(v, ver)
    meter = energy()
    with TemporaryDirectory(dir=clean.HERE) as d:
        out = Path(d)
        cli = fresh(out, base)
        print("cli", cli, flush=True)
    before = perf_counter()
    with TemporaryDirectory(dir=clean.HERE) as d:
        item = clean.run(
            ["/trial.py"],
            Path(d),
            gpu=True,
            timeout=1200,
            program=(R / "exercise.py").resolve(),
            wrappers=[k.resolve() for k in source],
        )
    live = json.loads(item)
    live["seconds"] = perf_counter() - before
    after = energy()
    seen = compare(live, live["calls"], base)
    assert cli["commands"]["columns"]["choices"] == live["calls"]["columns"]["steps"]
    assert counts == closures(v, ver)
    c.verify(bound)
    cost = c.cost(t)
    assert int(cost["memory.swap.peak"]) == 0 and cost["wall_s"] < 5400
    target = A / "check.json"
    record = dict(
        verified=True,
        stage="check",
        trial=pin,
        manifest=ver,
        resources=counts,
        matching=seen,
        cost=cost,
        bindings=bound,
        board=dict(joules=money(meter, after), boundary=[meter, after]),
        shell=cli,
        service=live,
    )
    val = c.save(target, record)
    assert c.read(target, val)["verified"]
    print("check", val, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
