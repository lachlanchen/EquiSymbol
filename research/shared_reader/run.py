"""Rebuild the public checkout and compare independent requests to the two sealed releases."""

from collections import defaultdict
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from radial.stream_folio import png
from equisymbol.visual_dialogue import ink
from research.sightline import checkout
from research.visual_dialogue import common as c
from research.follow_ink import machine
from research.ink_prediction import study as photo, sources, audit, emit
from research.diagram_coupling import study as diagram, series, deck, assess

BASE = c.BASE / "shared-reader"
PRIVATE = c.HOME / "shared-reader"
CODE = Path("research/shared_reader")
SMALL = Path("sightline-model-files.txt")
RESULT = BASE / "result.json"
COUNT = 32
PLAN = "2ec2a1128897a8a4fc9870fcf94fc9364cbaf6de734c00341dea59bc75ddb943"


def copy(directory):
    paths = checkout.list_files(SMALL.read_text())
    assert SMALL in paths and Path("equisymbol/sightline_model.py") in paths
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    listing = subprocess.check_output(
        ["git", "ls-tree", "-r", rev, "--", *map(str, paths)], text=True
    )
    tree = {
        path: meta.split()[2]
        for line in listing.splitlines()
        for meta, path in [line.split("\t", 1)]
    }
    assert sorted(map(str, paths)) == sorted(tree)
    data = {}
    for src in paths:
        if not src.is_file() or src.is_symlink():
            raise ValueError("Need a regular file")
        dest = directory / src
        dest.parent.mkdir(exist_ok=True, parents=True)
        if (
            tree[str(src)]
            != subprocess.check_output(
                ["git", "hash-object", str(src)], text=True
            ).strip()
        ):
            raise ValueError(f"Changed release at {src}")
        os.link(src, dest)
        data[str(src)] = c.sha(src)
    return dict(
        commit=rev,
        software=sum(x.stat().st_size for x in paths if x.suffix != ".safetensors"),
        safetensors=sum(x.stat().st_size for x in paths if x.suffix == ".safetensors"),
        files=data,
        count=len(data),
    )


def select(rows):
    keep = {}
    for i, v in enumerate(rows):
        assert i == v["row"]
        keep.setdefault(v["rgb"], i)
    if len(keep) < COUNT:
        raise ValueError("Insufficient pictures")
    return tuple(keep.values())[:COUNT]


def index(book, rows, originals):
    keep = select(rows)
    done = []
    for j, src in enumerate(originals):
        if j not in keep:
            continue
        rec = rows[j]
        assert (
            c.digest(src["image"]["bytes"]) == rec["source"]
            and c.digest(src["question"]) == rec["question"]
        )
        blob = src["image"]["bytes"]
        try:
            image = ink.photo(blob)
        except ValueError:
            image = sources.decode(blob)
            blob = png(image)
        assert ink.visual_hash(image) == rec["rgb"]
        ptr = c.digest(blob)
        if ptr not in book.namelist():
            book.writestr(ptr, blob)
        x = dict(row=j, file=ptr, rgb=rec["rgb"], question=src["question"])
        if "options" in rec:
            assert list(map(c.digest, src["options"])) == rec["options"]
            x["options"] = src["options"]
        done.append(x)
        if j == keep[-1]:
            break
    assert tuple(x["row"] for x in done) == keep
    return done


def same(x, y):
    skip = {"elapsed", "through_export"}
    return {k: v for k, v in x.items() if k not in skip} == {
        k: v for k, v in y.items() if k not in skip
    }


def earlier(root, h_pin, s_pin):
    h = photo.read("sealed", h_pin)
    assert h["cases"] == 53084
    expected = {}
    samples = {}
    bound = {}
    points = {}
    with ZipFile(root / "pictures.zip", "x") as book, sources.Transfer(
        h["inputs"]
    ) as cache:
        rows = cache.turns
        points["photo"] = {i: rows[i] for i in select(rows)}
        samples["photo"] = index(book, rows, sources.source_rows())
        for arm, info in audit.arms(h["emissions"]).items():
            bound[arm] = info["weight_sha256"]
            for t in audit.walk(cache, emit.SCENES, info, pictures=False):
                i = t["row"]
                if i in points["photo"]:
                    expected[arm, "photo", i, t["view"]] = t
        rows, items, _ = assess.verified(s_pin)
        points["choice"] = {i: rows[i] for i in select(rows)}
        samples["choice"] = index(book, rows, deck.records())
        for i, decisions in enumerate(assess.votes(items)):
            if i not in points["choice"]:
                continue
            for arm, t in decisions.items():
                assert t["row"] == i and t["rgb"] == rows[i]["rgb"]
                for tag in series.views(arm):
                    if tag == "exchanged" or (
                        tag.startswith("omit") and tag != "omit3"
                    ):
                        continue
                    k = "three" if tag == "omit3" else tag
                    expected[arm, "choice", i, k] = t
    assert len(expected) == 608
    sha = c.save(root / "index.json", samples)
    return expected, bound, points, sha


def drift(x, y):
    assert len(x) == len(y) > 0
    return max(abs(float(a) - float(b)) for a, b in zip(x, y, strict=True))


def compare(a, arm, ref, src):
    key = (arm, a["task"], a["row"], a["method"])
    t = ref[key]
    row = src[key[1]][key[2]]
    assert a["source"] == row["rgb"]
    if key[1] == "photo":
        if a["question"] != row["printed"]:
            raise ValueError("Changed printed question")
        r = a["record"]
        w = t["record"]
        return dict(
            text=r["text"] == w["text"],
            stop=r["stop"] == w["stop"],
            packet=a["answer"] == t["packet"],
            decisions=a["marks"] == t["marks"] and r["feedback"] == w["feedback"],
            including_tie_counts=r == w,
        )
    tag = "omit3" if key[-1] == "three" else key[-1]
    keys = series.views(arm)[tag]
    link = {k: i for i, k in enumerate(("printed", *series.CROSS, *series.TOGETHER))}
    sheets = [] if tag == "typed" else [row["panels"][link[k]]["pixels"] for k in keys]
    if a["views"] != sheets:
        raise ValueError("Changed diagram presentation")
    target = t["arms"][tag]
    measured = row["packets"][a["index"]]
    assert (measured["stream"], measured["glyphs"], measured["png"]) == (
        a["plate"],
        a["glyphs"],
        a["rendered"],
    )
    raw = max(
        drift(t["measure"][k]["utilities"], u["utilities"])
        for k, u in zip(keys, a["raw"], strict=True)
    )
    return dict(
        index=a["index"] == target["index"],
        command=a["command"] == target["command"],
        plate=a["plate"] == target["stream"],
        rendered=a["rendered"] == target["png"],
        raw_max=raw,
        score_max=drift(target["scores"], a["scores"]),
    )


def summarize(ledger, expected, pins, points):
    rows = ledger["readers"]
    byarm = {}
    found = set()
    for arm in photo.ARMS:
        study = rows[arm]
        assert study["about"]["adapter_sha256"] == pins[arm]
        groups = defaultdict(list)
        for a in study["answers"]:
            key = (arm, a["task"], a["row"], a["method"])
            assert key not in found
            found.add(key)
            x = compare(a, arm, expected, points)
            groups[key[1] + "/" + key[3]].append((a, x))
        metrics = {}
        for name, sample in groups.items():
            assert len(sample) == COUNT
            fields = list(sample[0][1])
            metrics[name] = dict(
                n=len(sample),
                regions=sum(a["regions"] for a, x in sample),
                median_s=median(a["elapsed"] for a, x in sample),
                through_export_s=median(a["through_export"] for a, x in sample),
                same={
                    k: sum(x[k] for a, x in sample)
                    for k in fields
                    if not k.endswith("_max")
                },
                drift={
                    k: max(x[k] for a, x in sample)
                    for k in fields
                    if k.endswith("_max")
                },
            )
        byarm[arm] = dict(
            arm=study["about"],
            groups=metrics,
            seconds=study["seconds"],
            attach=study["attach"],
        )
    assert found == set(expected)
    orig = {(x["row"], x["task"], x["method"]): x for x in rows["original"]["answers"]}
    checks = rows["reset"]["answers"]
    assert len(checks) == 4 and rows["original"]["about"] == rows["reset"]["about"]
    for a in checks:
        assert a["row"] == next(iter(points[a["task"]]))
        assert same(orig[a["row"], a["task"], a["method"]], a)
    return byarm


def main(plan, h_pin, s_pin, href, sref):
    tick = c.start()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    assert plan == PLAN
    c.check(BASE / "protocol.md", plan)
    h = photo.read("recount", href)
    s = diagram.read("recount", sref)
    assert (
        h["bindings"][str(photo.path("sealed"))] == h_pin
        and s["bindings"][str(diagram.path("sealed"))] == s_pin
    )
    pins = c.pins(
        [
            BASE / "protocol.md",
            photo.path("sealed"),
            diagram.path("sealed"),
            photo.path("recount"),
            diagram.path("recount"),
            SMALL,
            CODE / "run.py",
            CODE / "use.py",
            "research/sightline/checkout.py",
            "research/follow_ink/machine.py",
        ]
    )
    PRIVATE.mkdir(exist_ok=True, parents=True, mode=0o700)
    with TemporaryDirectory(dir=PRIVATE) as tmp:
        work = Path(tmp).resolve()
        tree = work / "clean"
        req = work / "originals"
        req.mkdir()
        clean = copy(tree)
        assert not (tree / ".local").exists()
        expected, adapters, points, roster = earlier(req, h_pin, s_pin)
        print("matched", len(expected), roster, flush=True)
        before = machine.sample(0)
        installation = checkout.run(tree, "equisymbol.setup_sightline")
        assert installation["result"]["alphabet"] == "linked"
        ready = machine.sample(0)
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        for var in ["PYTHONPATH", "EQUISYMBOL_ILM_ROOT"]:
            env.pop(var, None)
        raw = work / "individual.json"
        start = perf_counter()
        subprocess.run(
            [sys.executable, "-m", "research.shared_reader.use", req, raw, roster],
            env=env,
            cwd=tree,
            check=True,
        )
        wall = perf_counter() - start
        end = machine.sample(0)
        digest = c.sha(raw)
        path = PRIVATE / (digest + ".json")
        if path.exists():
            c.check(path, digest)
        else:
            os.link(raw, path)
        calls = c.read(path, digest)
        if calls.pop("source") != roster:
            raise ValueError("Unrelated release")
        report = summarize(calls, expected, adapters, points)
        del calls["readers"]
    inv = pins | clean["files"]
    c.verify(inv)
    meta = dict(
        projection=roster,
        checkout=clean,
        bindings=pins,
        readers=report,
        tasks=608,
        reset=4,
        ledger=digest,
        observed=calls,
        installation=installation,
        samples=[before, ready, end],
        whole_board_j=machine.consumed(before, end),
        reader_j=machine.consumed(ready, end),
        process_s=wall,
        cost=c.cost(tick),
    )
    print(c.save(RESULT, meta), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
