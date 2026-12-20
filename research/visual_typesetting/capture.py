"""One title release, twelve complete view and writer combinations, one freeze."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys

from safetensors.torch import load_file
from equisymbol.visual_dialogue import columns, volume, library, letterpress
from research.visual_dialogue import common as c, device, prepare as planes, responses
from research.inline_glyphs import capture as previous, fit as original, rollout, traces
from research.visual_library import ledger
from . import views as v, prepare, choose as d, fit

SEAL = d.E / "freeze.json"
WRITER = "e5f16d98cb35619cdea80cee831c70c88cc4cc8989200855955305e62ddd7130"


def inputs(rep, drop):
    first = original.check("split", WRITER)
    a, b = [fit.check(k, pin) for k, pin in zip(prepare.ARMS, (rep, drop), strict=True)]
    for key in ("trial", "parent", "initial"):
        assert a[key] == b[key]
    assert a["order"]["assignments"] == b["order"]["assignments"]
    assert first["parent"] == a["parent"] and a["terminal"] != b["terminal"]
    # The two trained states share one signed trial with the full source table.
    trial = c.read(fit.TRIAL, a["trial"])
    names = [d.P / s for s in ("capture.py", "views.py", "grade.py")]
    files = {
        **first["bindings"],
        **trial["bindings"],
        str(fit.TRIAL): a["trial"],
        **c.pins(names),
        str(original.files("split")[0]): WRITER,
        str(fit.locations("repetition")[0]): rep,
        str(fit.locations("omission")[0]): drop,
        str(d.SOURCE): prepare.SOURCE,
    }
    c.verify(files)
    # The signed rank sequence already fixes the ordinal used by the old writer.
    rows = [dict(r, ordinal=i) for i, r in enumerate(d.inputs(prepare.SOURCE))]
    return files, dict(split=first, repetition=a, omission=b), rows


def activate(trunk, arm, spec):
    if arm in ("head", "split"):
        return previous.activate(trunk, arm, spec)
    net = letterpress.Writer(trunk)
    net.load_state_dict(
        load_file(c.check(fit.locations(arm)[2], spec["weights"])), strict=True
    )
    return net.eval().requires_grad_(False).to(trunk.device)


def inspect(arm, pin, files, spec, source, headings=None):
    path, root = v.locations(arm)
    doc = c.read(path, pin)
    assert (
        doc["arm"] == arm
        and doc["bindings"] == files
        and doc["gpu"]["base"] == spec["gpu"]["base"]
    )
    assert set(doc["files"]) == set(v.FILES) and (headings is None) == (arm == v.HEAD)
    for key, h in doc["files"].items():
        c.check(root / key, h)

    def get(j):
        return list(c.consume(root / v.FILES[j], doc["files"][v.FILES[j]]))

    rows, times = get(0), get(2)
    assert traces.account(times) == doc["seconds"]
    seen = set()
    counts = Counter()
    decoded = []
    with ZipFile(root / v.FILES[1]) as z, volume.library() as book:
        for i, (r, x, t) in enumerate(zip(source, rows, times, strict=True)):
            assert traces.identity(r) == x["source"] and t["rank"] == r["rank"]
            if headings is None:
                decoded.append([])
            else:
                pages, status, same = v.tables(book, r, headings[i])
            for j, (q, turn) in enumerate(zip(r["questions"], x["turns"], strict=True)):
                counts["requests"] += 1
                assert turn["question"] == q["question"]
                if headings is None:
                    ledger.picture(q)
                    assert turn["title"]["limit"] == columns.MAX_TITLE
                    title = responses.replay(z, turn["title"], seen)
                    _, outcome = library.read_page(book, title)
                    assert turn["status"] == outcome
                    counts[outcome] += 1
                    decoded[i].append(title)
                    continue
                claims = turn["views"]
                assert turn["shared"] == same[j] and set(claims) == set(v.VIEWS)
                assert turn["status"] == status[j]
                if same[j]:
                    assert claims["actual"] == claims["supplied"]
                counts["shared"] += int(same[j])
                for key, view in claims.items():
                    table = pages[key][j]
                    if table is None:
                        assert view is None and key == "actual"
                        continue
                    assert ledger.summary(table) == view["input"]
                    v.replay(z, seen, arm, view["answer"], table)
                    counts[key] += 1
            if i % 32 == 31:
                print("replayed", arm, i + 1, counts["requests"], len(seen), flush=True)
        assert len(seen) == doc["packets"] == len(z.namelist())
        assert set(z.namelist()) == {h + ".eqg" for h in seen}
    assert dict(counts) == doc["counts"] and counts["requests"] == len(source) * 6
    return decoded if headings is None else rows


def capture(arm, rep, drop, head=None):
    start = c.start()
    path, root = v.locations(arm)
    if path.exists() or root.exists():
        raise FileExistsError(root)
    files, specs, source = inputs(rep, drop)
    spec = specs.get(arm, specs["split"])
    assert (head is None) == (arm == v.HEAD)
    if head is not None:
        decoded = inspect(v.HEAD, head, files, spec, source)
        files[str(v.locations(v.HEAD)[0])] = head
    counts = Counter()
    seen = set()
    gpu = {}
    times = []
    rows = []
    v.HOME.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=v.HOME) as tmp:
        folder = Path(tmp) / arm
        folder.mkdir()
        if arm in prepare.ARMS:
            letterpress.alphabet()
        with volume.library() as book, ZipFile(folder / v.FILES[1], "x") as archive:
            proc = planes.processor()
            with device.open_reader(gpu) as trunk:
                model = activate(trunk, arm, spec)
                begun = device.tick()
                for i, r in enumerate(source):
                    args = (book, proc, trunk, model, r, archive, seen, counts)
                    if arm == v.HEAD:
                        row, t = rollout.headings(*args)
                    else:
                        row, t = v.write(*args, decoded[i])
                    rows.append(row)
                    times.append(t)
                    if i == 0 or i % 8 == 7:
                        print(
                            "saved",
                            arm,
                            i + 1,
                            len(seen),
                            round(device.tick() - begun, 2),
                            flush=True,
                        )
        assert gpu["base"] == spec["gpu"]["base"] and counts["requests"] == 6 * len(
            source
        )
        c.rows(folder / v.FILES[0], rows)
        c.rows(folder / v.FILES[2], times)
        hashes = {name: c.sha(folder / name) for name in v.FILES}
        c.verify(files)
        folder.rename(root)
    rec = dict(
        arm=arm,
        bindings=files,
        files=hashes,
        packets=len(seen),
        seconds=traces.account(times),
        counts=counts,
        gpu=gpu,
        cost=c.cost(start),
    )
    print("released", arm, c.save(path, rec), rec["cost"])


def verify(rep, drop, head, releases):
    if set(releases) != set(v.ARMS):
        raise ValueError("All three terminal releases are required")
    files, specs, source = inputs(rep, drop)
    headings = inspect(v.HEAD, head, files, specs["split"], source)
    files[str(v.locations(v.HEAD)[0])] = head
    records = {
        k: inspect(k, releases[k], files, specs[k], source, headings) for k in v.ARMS
    }
    return files, source, records


def freeze(rep, drop, head, split, regular, omitted):
    clock = c.start()
    if SEAL.exists():
        raise FileExistsError(SEAL)
    releases = dict(zip(v.ARMS, (split, regular, omitted), strict=True))
    files, source, records = verify(rep, drop, head, releases)
    obj = dict(
        rep=rep,
        drop=drop,
        head=head,
        releases=releases,
        bindings=files,
        families=len(source),
        counts={k: sum(len(r["turns"]) for r in val) for k, val in records.items()},
        cost=c.cost(clock),
    )
    print("verified", c.save(SEAL, obj), obj["cost"])


def reopen(pin):
    rec = c.read(SEAL, pin)
    files, source, records = verify(
        rec["rep"], rec["drop"], rec["head"], rec["releases"]
    )
    assert files == rec["bindings"] and len(source) == rec["families"]
    assert rec["counts"] == dict.fromkeys(v.ARMS, 6 * len(source))
    return rec, source, records


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze(*sys.argv[2:])
    else:
        capture(*sys.argv[1:])
