"""Verify a Visual Desk browser run and release aggregates and two saved readings.

The local logs retain the pages, screenshots and app messages. Only the desktop
practice page and its two previous published turns may be exported here.
"""

import json
import re
import sys
from pathlib import Path
from hashlib import sha256

WORK = Path(".local/stream-v1/visual-desk")
PUBLIC = Path("evidence/stream-v1/visual-desk")
PAGES = Path("docs/reading")
ROLES = {
    "desk",
    "held",
    "books",
    "bilingual",
    "reports",
    "memory",
    "reviews",
    "leaf",
    "offline",
    "packets",
}


def digest(data):
    return sha256(data).hexdigest()


def sha(p):
    return digest(p.read_bytes())


def verify_files(folder, files, *, exact=False):
    if exact:
        assert files.keys() == {
            str(p.relative_to(folder))
            for p in folder.rglob("*")
            if p.is_file() and p != folder / "result.json"
        }
    for name, pin in files.items():
        p = folder / name
        assert p.resolve().is_relative_to(folder.resolve()) and sha(p) == pin, name


def read(args):
    table = {}
    for arg in args:
        key, tag, pin = arg.split("/")
        assert key not in table and re.fullmatch("[a-zA-Z0-9]+", tag)
        assert re.fullmatch("[a-f0-9]{64}", pin)
        folder = (WORK / "reports" if key == "reports" else WORK) / tag
        f = folder / ("checked.json" if key == "offline" else "result.json")
        raw = f.read_bytes()
        assert digest(raw) == pin, key
        table[key] = (json.loads(raw), folder, pin)
    assert table.keys() in (ROLES, ROLES | {"unified"})
    assert table["offline"][1] == table["leaf"][1]
    return table


def desk(d, home):
    assert d["mode"] == "alone"
    verify_files(home, d["saved"], exact=True)
    turns = {r["name"]: r for r in d["items"]}
    assert len(turns) == d["calls"] == len(d["items"])
    assert sum(r["packets"] for r in turns.values()) == d["packets"]
    assert sum(r["marks"] for r in turns.values()) == d["marks"]
    assert turns["new"]["answer"] == turns["as-question"]["question"]
    assert turns["as-question"]["answer"] == turns["as-page"]["page"]
    assert (
        turns["ids"]["answer"] == turns["phone"]["answer"] == turns["first"]["answer"]
    )
    assert (
        turns["files"]["page"]
        == turns["files"]["question"]
        == turns["second"]["answer"]
    )
    assert turns["two-pictures"]["channel"] == ["image", "image"]
    assert turns["ids"]["channel"] == ["tokens", "tokens"]
    for key in ("first", "second", "two-pictures", "opaque"):
        for part in ("page", "question", "answer"):
            assert sha(home / key / (part + ".eqg")) == turns[key][part]
        assert sha(home / key / "answer.png") == turns[key]["answer_png"]
    return turns


def saved(table, turns):
    live, folder, pin = table["leaf"]
    offline = table["offline"][0]
    assert live["return_packet"] == turns["first"]["answer"]
    assert (
        offline["inputs"] == pin
        and offline["n"] == len(offline["checks"]) == 2 * len(live["rows"]) == 12
    )
    public = {}
    for key, row in live["rows"].items():
        doc = folder / key / "reading.html"
        assert sha(doc) == row["page"] and doc.stat().st_size == row["bytes"]
        assert sha(folder / key / "return.json") == row["trace"]
        checks = [r for r in offline["checks"] if r["key"] == key]
        assert len(checks) == 2 and {r["phone"] for r in checks} == {False, True}
        assert checks[0]["files"] == checks[1]["files"] and all(
            r["offline"] for r in checks
        )
        if key in ("first", "second"):
            for part in ("question", "page", "answer"):
                assert checks[0]["files"][part + ".eqg"] == turns[key][part]
            assert checks[0]["files"]["answer.png"] == turns[key]["answer_png"]
            public[key] = doc.read_bytes()
    assert (
        len(public) == 2
        and sum(len(x["files"]) for x in offline["checks"]) == offline["files"]
    )
    return public


def rows_for(name, d):
    kind = "mobile" if name == "memory" else "phone"
    rows = d["items"] if name == "books" else d["rows"]
    assert {r[kind] for r in rows} == {False, True}
    result = dict(
        observations=len(rows),
        desktop=sum(not r[kind] for r in rows),
        phone=sum(r[kind] for r in rows),
    )
    if name in {"held", "bilingual", "reviews", "unified"}:
        assert d["calls"] == len(rows)
        assert d["packets"] == sum(r.get("packets", 0) for r in rows)
        assert all(r[k] for r in rows for k in r if k.endswith("_matches"))
        result["packets"] = d["packets"]
    if name == "books":
        assert len(rows) == d["n"]
        assert d["answered"] == sum("answer" in x for x in rows)
        assert d["ink"] == sum(r.get("drawings", 0) for r in rows)
        assert d["reuse"]["selected"] == d["reuse"]["from_ink"]
        assert any(
            r.get("unidentified", 0) > 0 and r["answer"] == d["reuse"]["original"]
            for r in rows
        )
        result.update(
            drawings=d["ink"], answers=d["answered"], single_drawing_reused=True
        )
    if name == "memory":
        assert len(rows) == d["verified"] == 12
        assert all(rows[i]["book"] == rows[i + 6]["book"] for i in range(6))
        result.update(identical_bookmarks=6)
    if name == "reports":
        assert all(r["matched"] for r in rows)
        result.update(returned=sum("answer" in r for r in rows))
    return result


def verify(table):
    d, home, pin = table["desk"]
    turns = desk(d, home)
    assets = {PAGES / (k + ".html"): v for k, v in saved(table, turns).items()}
    for name in ("desktop", "phone", "photos"):
        fn = name + ".png"
        assets[PUBLIC / "screens" / fn] = (home / fn).read_bytes()
    api, directory, _ = table["packets"]
    assert api["verified"] and api["browser"] == pin
    verify_files(directory, api["files"], exact=True)
    assert api["calls"][0]["answer"] == turns["two-pictures"]["answer"]
    exits = [a["code"] for a in api["cli"]]
    assert exits[0] == 0 and len(exits) == 3 and all(exits[1:])
    readings = {}
    bindings = {}
    memory = []
    for key, (run, _, _) in sorted(table.items()):
        if key in {"offline"}:
            continue
        if key != "reports":
            for p, h in run.get(
                "inputs", run.get("bindings", run.get("files", {}))
            ).items():
                source = Path(p).resolve().relative_to(Path.cwd())
                assert sha(source) == h
                if source.parts[0] in {
                    "research",
                    "equisymbol",
                    "evidence",
                    "tests",
                    "tools",
                    "radial",
                }:
                    assert bindings.setdefault(str(source), h) == h
        else:
            for p, h in [
                ("research/visual_desk/nhc_browser.py", run["source"]),
                ("research/visual_desk/browser.py", run["browser"]),
                ("evidence/stream-v1/visual-desk/reports-result.json", run["initial"]),
            ]:
                assert sha(Path(p)) == h == bindings.setdefault(p, h)
        if key == "packets":
            continue
        proc = run[
            {"reports": "reader", "memory": "after", "desk": "resources"}.get(
                key, "terminal"
            )
        ]
        assert (
            proc["memory.max"] <= 10 << 30
            and proc["memory.swap.max"] == proc["memory.swap.current"] == 0
        )
        memory.append(proc["memory.peak"])
        if key not in {"desk", "leaf"}:
            assert run.get("verified", True)
            readings[key] = rows_for(key, run)
    off = table["offline"][0]
    practice = []
    for name in (
        "first",
        "second",
        "new",
        "ids",
        "files",
        "two-pictures",
        "phone",
        "as-page",
        "as-question",
    ):
        row = turns[name]
        practice.append(
            {
                k: row[k]
                for k in (
                    "name",
                    "page",
                    "question",
                    "answer",
                    "answer_png",
                    "seconds",
                    "packets",
                    "marks",
                    "channel",
                )
            }
        )
    contents = dict(
        inputs={k: t[2] for k, t in sorted(table.items())},
        bindings={**bindings, "research/visual_desk/publish.py": sha(Path(__file__))},
        browser=d["browser"],
        mode=d["mode"],
        standalone={k: d[k] for k in ("calls", "packets", "marks", "seconds")},
        practice=practice,
        reader_peak_bytes=max(memory),
        reader_swap_bytes=0,
        replays=readings,
        cli_exit_codes=exits,
        python_calls=len(api["calls"]),
        saved={k: off[k] for k in ("n", "files", "marks", "highlights", "bytes")},
        files={str(p): digest(b) for p, b in assets.items()},
        verified=True,
    )
    assets[PUBLIC / "delivery.json"] = (
        json.dumps(contents, allow_nan=False, indent=2) + "\n"
    ).encode()
    return assets


def release(assets):
    for p, b in assets.items():
        if p.exists() and p.read_bytes() != b:
            raise FileExistsError(p)
    for p, b in assets.items():
        p.parent.mkdir(exist_ok=True, parents=True)
        if not p.exists():
            with p.open("xb") as f:
                f.write(b)
        assert p.read_bytes() == b
        print(p, digest(b))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions.")
    release(verify(read(sys.argv[1:])))
