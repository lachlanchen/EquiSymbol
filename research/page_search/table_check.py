"""Reduce actual local responses without distributing dictionary scans."""

from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from PIL import Image
from equisymbol.visual_dialogue import print_run, reading
from research.page_rhythm.notices import ASK, TEXT, DOORS, inputs, png
from .visit import series


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path, h):
    assert hashfile(path) == h
    return json.loads(path.read_bytes())


def save(original, folder, name):
    dst = folder / name
    dst.parent.mkdir(exist_ok=True, parents=True)
    data = (original / name).read_bytes()
    with dst.open("xb") as f:
        f.write(data)


def routes(root, pin, folder):
    actual = read(root / "results.json", pin)
    assert list(actual) == [row[0] for row in series()]
    addresses = {}
    for key, kind, wanted, arm, text in series():
        info = actual[key]
        record = root / key
        raw = json.loads((record / "turn.json").read_bytes())
        assert raw["event"] == "done"
        a = raw["answer"]
        assert (
            info["question"] == text
            and info["kind"] == kind
            and info["arm"] == a["arm"] == arm
        )
        cmd = a["trace"]["reference_action"]
        flag = cmd["action"] == "book"
        assert info["chosen"] == cmd["action"] and info["correct_action"] == (
            flag == wanted
        )
        b = (record / "action.eqg").read_bytes()
        mark = reading.restore({"glyphs.eqg": b}).spelling()
        assert b == b64decode(cmd["stream"]) and mark == cmd["letter"]
        assert (mark == "A") == flag == (a["mode"] == "illustrate")
        packet = (record / "answer.eqg").read_bytes()
        symbols = reading.opaque(packet)
        picture = (record / "answer.png").read_bytes()
        assert packet == b64decode(a["stream"]) and picture == b64decode(a["png"])
        assert info["response"] == sha256(packet).hexdigest()
        assert info["stop"] == a["stop"] and info["text"] == a["text"]
        assert len(symbols) == info["count"] and symbols.fingerprint == a["hash"]
        trace = a["trace"]["answer"] if flag else a["trace"]
        with Image.open(BytesIO(picture)) as obj:
            assert print_run.recover(obj, trace["boxes"]) == symbols
        item = dict(
            kind=kind,
            question=text,
            reference=wanted,
            chosen=cmd["action"],
            decision=mark,
            positions=cmd["positions"],
            margin=cmd["margin"],
            s=info["elapsed"],
            stop=a["stop"],
            cells=len(symbols),
            response=info["response"],
            files={f.name: hashfile(f) for f in sorted(record.iterdir())},
        )
        if flag:
            src = a["trace"]["sheet"]
            drawings = reading.opaque((record / "drawings.eqg").read_bytes())
            assert (
                tuple(symbols.cells[q["cell"]] for q in a["aligned"]) == drawings.cells
            )
            item["entry"] = src["title"]
            item["fields"] = []
            for q in a["aligned"]:
                e = src["entries"][q["number"] - 1]
                assert q["digest"] == e["digest"]
                item["fields"].append([q["number"], e["field"]])
            assert (record / "paper.png").read_bytes() == b64decode(a["sheet"])
        else:
            item["text"] = a["text"]
            for f in record.iterdir():
                if f.name in {
                    "answer.png",
                    "answer.eqg",
                    "view.png",
                    "request.png",
                    "request.eqg",
                    "action.eqg",
                }:
                    save(root, folder, key + "/" + f.name)
        addresses[key] = item
    return addresses


def changes(root, pin, folder):
    obj = read(root / "result.json", pin)
    assert obj["source"] == TEXT and len(obj["ordered"]) == 16
    turns = iter(obj["ordered"])
    correct = [0, 0]
    for r, img in inputs():
        for z in (0, 1):
            row = next(turns)
            assert row["restored"] == bool(z) and all(r[k] == row[k] for k in r)
            name = row["name"]
            assert (root / name / "notice.png").read_bytes() == png(img)
            for file, field in [
                ("notice.png", "source"),
                ("answer.png", "answer"),
                ("answer.eqg", "packet"),
            ]:
                assert hashfile(root / name / file) == row[field]
                save(root, folder, name + "/" + file)
            if not z:
                save(root, folder, name + "/window.png")
            packet = (root / name / "answer.eqg").read_bytes()
            got = reading.restore({"glyphs.eqg": packet}).spelling()
            assert ASK[row["which"]] == row["question"] and row["text"] == got
            exact = row["stop"] == "close" and got == DOORS[row["which"] ^ row["flip"]]
            assert row["exact"] == exact
            correct[z] += int(exact)
    assert correct == [obj["automatic"], obj["raw"]]
    save(root, folder, "result.json")
    return correct


def main(path):
    spec = json.loads(Path(path).read_bytes())
    target = Path(spec["out"])
    assert not target.exists()
    assert (
        hashfile(Path("evidence/stream-v1/page-search/table.json"))
        == spec["installation"]
    )
    with TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / "checked"
        x = routes(Path(spec["turns"]), spec["requests"], folder)
        y = changes(Path(spec["notices"]), spec["notice_result"], folder)
        files = {
            str(p.relative_to(folder)): hashfile(p)
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        }
        report = dict(
            installation=spec["installation"],
            requests=spec["requests"],
            notice=spec["notice_result"],
            runtime=spec["visitor"],
            turns=x,
            notices=y,
            files=files,
            code={
                p: hashfile(Path(p))
                for p in (
                    "research/page_search/visit.py",
                    "research/page_search/table_check.py",
                    "research/page_rhythm/notices.py",
                )
            },
        )
        (folder / "check.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )
        folder.rename(target)
    print(len(x), y, hashfile(target / "check.json"))


if __name__ == "__main__":
    main(*sys.argv[1:])
