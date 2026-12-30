"""Recheck complete lists on a CPU and reproduce each quotation from its pixels."""

from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter
from zipfile import ZipFile

from PIL import Image
from equisymbol import list_page as app
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue.print_run import recover
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio
from research.answer_sets import pictures, study as original
from research.reading_lists import study as previous
from research.visual_dialogue import common as c

AREA = "list-application"
A = c.BASE / AREA
W = c.HOME / AREA
PROTOCOL = "98d9e1fd1ae91e992d7d0fa3dd4963744e70b00ff84ab9a3a113958d21aab755"
IMAGES = "ee7892eaecfa4cff1f00565fbf46a67460aff56661d80d87ddc16b854c9a6714"
PASS = "fc2aa220e88e0c092232b63d00b31008570b44fe014f09ff41fef321cce09297"
CHECK = "0810934a1fcbf51cb7380a923b4437ef62505300341530664af3d56f01d551ac"
LAYOUTS = ("clean", "jpeg", "typed")
SAMPLES = 32
COLLECTIONS = ("basic", "extension", "zhidao", "search")
RULES = ("parts", "mode")


def select(records):
    counts = Counter()
    out = []
    for i, row in enumerate(records):
        k = row["collection"]
        assert k in COLLECTIONS
        if row["p"] is None or row["q"] is None or counts[k] == SAMPLES:
            continue
        out.append((i, counts[k], row))
        counts[k] += 1
    assert all(counts[k] == SAMPLES for k in COLLECTIONS)
    return out


def unpack(files, k, record):
    ink = files[k + ".eqg"]
    assert (
        c.digest(ink) == record["packet"]
        and c.digest(files[k + ".png"]) == record["png"]
    )
    tape = Carrier.receive(lexicon(), ink)
    assert not tape.corrections and len(tape.ink) == record["marks"]
    assert len(tape.unidentified) == record["unidentified"]
    assert record["text"] == (None if tape.unidentified else "".join(tape.characters))
    assert record["addresses"] == (None if tape.unidentified else list(tape.addresses))
    with Image.open(BytesIO(files[k + ".png"])) as img:
        assert recover(img, record["boxes"]) == tape.ink
    return tape.ink


def inspect(result):
    d, files = result.record, result.files
    assert d["weights"] == app.WEIGHTS
    page = unpack(files, "page", d["page"])
    unpack(files, "question", d["question"])
    assert set(d["decisions"]) == set(RULES)
    assert set(d["items"]) == set().union(*map(set, d["decisions"].values()))
    for key, row in d["items"].items():
        a, b = row["start"], row["stop"]
        assert 0 <= a < b <= len(page)
        source = unpack(files, key + "-source", row["source"])
        answer = unpack(files, key + "-answer", row["answer"])
        assert len(source) == len(answer) == b - a
        assert source == Folio(page.cells[a:b])
        assert c.digest(files[key + "-context.png"]) == row["preview"]

    def sort(item):
        return item["start"], item["stop"]

    out = {}
    for name in RULES:
        rows = [d["items"][key] for key in d["decisions"][name]]
        assert sorted(rows, key=sort) == rows
        out[name] = [
            (x["start"], x["stop"], x["source"]["packet"], x["answer"]["packet"])
            for x in rows
        ]
    return out


def expected(old):
    assert not old["error"] and old["answer"] is not None
    a = old["answer"]
    return {
        k: sorted(
            (x["start"], x["stop"], x["original"], x["display"])
            for x in a["items"][: a["policy"]["sizes"][k]]
        )
        for k in RULES
    }


def exercise_cli(base, inputs, reference):
    root = W / base
    root.mkdir(mode=0o700)
    for i, blob in enumerate(inputs):
        (root / f"{i}.png").write_bytes(blob)
    out = "example"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    cmd = [
        sys.executable,
        "-E",
        "-B",
        str(Path("tools/reader_entry.py").resolve()),
        "lists",
        "--page",
        "0.png",
        "--read",
        "1.png",
        "--out",
        out,
    ]
    tic = perf_counter()
    p = subprocess.run(
        cmd, cwd=root, env=env, capture_output=True, check=True, timeout=240
    )
    elapsed = perf_counter() - tic
    expected_line = {k: reference.summary(k) for k in RULES}
    assert json.loads(p.stdout) == expected_line
    record = c.read(root / out / "reading.json")
    match = app.Lists(
        record,
        {
            f.name: f.read_bytes()
            for f in (root / out).iterdir()
            if f.suffix in (".eqg", ".png")
        },
    )
    assert reference.files == match.files
    assert inspect(match) == inspect(reference)
    assert c.sha(root / out / "index.html") == c.digest(app.view(record))
    return dict(
        cli_s=elapsed,
        output=c.digest(p.stdout),
        files=c.pins(sorted((root / out).iterdir())),
    )


def extra_channels(net, returned):
    packets = returned.files
    signature = inspect(returned)
    paired = app.read(net, packets["page.eqg"], packets["question.eqg"])
    assert inspect(paired) == signature
    ids = [returned.record[k]["addresses"] for k in ("page", "question")]
    native = all(x is not None for x in ids)
    if native:
        assert inspect(app.read(net, *ids)) == signature
    return dict(glyphs=True, native=native)


def summary(records):
    counts = {}
    for mode in LAYOUTS:
        items = [r for r in records if r["view"] == mode]
        assert len(items) == SAMPLES * len(COLLECTIONS)
        first = next((r["id"] for r in items if not all(r["same"].values())), None)
        counts[mode] = dict(
            cases=len(items),
            first_difference=first,
            unavailable=sum(r["error"] is not None for r in items),
            median_s=median(r["elapsed"] for r in items),
            different_sizes=sum(r["changed"] for r in items),
            quoted=sum(r["quoted"] for r in items),
            **{
                k: dict(
                    same=sum(r["same"][k] for r in items),
                    size=sum(r["size"][k] for r in items),
                )
                for k in RULES
            },
        )
    return counts


def supported(counts):
    return all(
        x[k]["same"] * 100 >= 99 * x["cases"] for x in counts.values() for k in RULES
    )


def main(external):
    assert external == CHECK and __debug__
    t = c.start()
    os.umask(0o077)
    assert int(c.cost(t)["memory.max"]) <= 11 << 30 and os.environ.get(
        "CUDA_VISIBLE_DEVICES", ""
    ) in ("-1", "")
    assert not (A / "result.json").exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert W.is_dir() and not W.is_symlink() and not W.stat().st_mode & 0o077
    path = Path("research/list_application")
    bindings = c.pins(
        [
            path / "run.py",
            path / "__init__.py",
            "equisymbol/page_packets.py",
            "equisymbol/list_page.py",
            "tools/reader_entry.py",
            "tools/ilm-local",
            "tools/ilm-lists",
            "equisymbol/document_eye/notice.py",
            "equisymbol/document_eye/runtime.py",
            "tests/test_list_application.py",
            "research/visual_dialogue/common.py",
            c.check(A / "protocol.md", PROTOCOL),
            c.check(original.path("pictures"), IMAGES),
            c.check(previous.path("check"), CHECK),
            c.check(previous.path("read"), PASS),
        ]
    )
    assert previous.read("check", CHECK)["decision"]["qualified"]
    source = original.read("pictures", IMAGES)
    reference = previous.read("read", PASS)
    assert reference["weights"] == app.WEIGHTS
    selected = select(original.rows(source, pictures.INDEX))
    wanted = {i for i, _, _ in selected}
    frozen = {
        (r["mode"], r["ordinal"]): r
        for r in previous.rows(reference, "outputs.jsonl.gz")
        if r["mode"] in LAYOUTS and r["ordinal"] in wanted
    }
    assert len(frozen) == len(LAYOUTS) * len(selected)
    tic = perf_counter()
    net = app.load()
    restore = perf_counter() - tic
    data = []
    probes = {}
    cli = {}
    with ZipFile(original.file(source, pictures.PAPER)) as source_pictures:
        for k in LAYOUTS:
            for i, order, entry in selected:
                group = entry["collection"]
                old = frozen[k, i]
                assert old["id"] == entry["id"]
                pair = pictures.material(source_pictures, entry, entry, k)
                assert list(map(c.digest, pair)) == old["source"]
                earlier = expected(old)
                tic = perf_counter()
                error = None
                try:
                    output = app.read(net, *pair)
                except ValueError as exc:
                    values = {name: None for name in RULES}
                    elapsed = perf_counter() - tic
                    error = type(exc).__name__
                    quoted = 0
                else:
                    elapsed = perf_counter() - tic
                    values = inspect(output)
                    quoted = len(output.record["items"])
                    if order == 0 and k == "clean":
                        cli[group] = exercise_cli(group, pair, output)
                    if order == 0 and k == "typed":
                        probes[group] = extra_channels(net, output)
                same = {key: earlier[key] == values[key] for key in RULES}
                size = {
                    key: values[key] is not None
                    and len(values[key]) == len(earlier[key])
                    for key in RULES
                }
                changed = values["parts"] != values["mode"]
                data.append(
                    dict(
                        view=k,
                        ordinal=i,
                        id=old["id"],
                        group=group,
                        inputs=old["source"],
                        earlier=earlier,
                        output=values,
                        error=error,
                        elapsed=elapsed,
                        same=same,
                        size=size,
                        changed=changed,
                        quoted=quoted,
                    )
                )
                if len(data) % 32 == 0:
                    print(
                        k,
                        len(data),
                        sum(all(r["same"].values()) for r in data),
                        round(sum(r["elapsed"] for r in data), 2),
                        flush=True,
                    )
    assert len(cli) == len(probes) == 4 and not any(r["error"] for r in data)
    report = summary(data)
    tables = c.rows(W / "checked.jsonl.gz", data)
    c.verify(bindings)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    out = c.save(
        A / "result.json",
        dict(
            stage="result",
            bindings=bindings,
            cost=cost,
            restore=restore,
            files={"checked.jsonl.gz": tables},
            material=IMAGES,
            release=CHECK,
            read=PASS,
            counts=report,
            cli=cli,
            channels=probes,
            verified=True,
            eligible_for_view=supported(report),
        ),
    )
    print("result", out, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
