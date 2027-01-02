"""Observe two selections whose input questions have the same text readout."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json

from equisymbol.paired_stream import PairedStrip
from research.field_batches import launch
from .illustrate import crossing
from .study import c, A


def compare(exe):
    page, queries, replies = crossing()
    result = []
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "marks.eqr").write_bytes(page.eqr)
        commands = []
        for i, q in enumerate(queries):
            name = f"request-{i}.eqr"
            (root / name).write_bytes(q.eqr)
            commands.append(
                dict(mode="answer", page={"file": "marks.eqr"}, question={"file": name})
            )
        (root / "jobs.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in commands)
        )
        clock, rows = launch.execute(
            exe,
            root,
            ["--table", "--batch", "jobs.jsonl", "--out", "response"],
            None,
            [0, 3],
        )
        base = root / "response"
        facts = launch.read_results(base, commands, rows)
        texts = []
        for i, (row, ref) in enumerate(zip(facts["items"], replies, strict=True)):
            folder = base / row["folder"]
            record = c.read(folder / "trace.json")
            screen = row["components"]
            assert screen["input"] == c.digest(page.eqr) and screen[
                "question"
            ] == c.digest(queries[i].eqr)
            texts.append(c.read(folder / "question" / "record.json")["text"])
            assert not record["writer_loaded"]
            same = False
            if "answer" in screen:
                answer = PairedStrip.loads(
                    (folder / "answer" / "reading.eqr").read_bytes()
                )
                assert (
                    answer == page.select(*record["bounds"])
                    and screen["answer"] == screen["citation"]
                )
                same = answer == ref
            result.append(
                dict(
                    index=record["table"]["index"],
                    target=[1 + i, 2],
                    both_planes=same,
                    hashes=screen,
                    expected=c.digest(ref.eqr),
                    status=record["status"],
                    anonymous=record["table"]["anonymous"],
                )
            )
        assert len(texts) == 2 and texts[0] == texts[1]
        private = {}
        # Only the constructed demonstration belongs in this directory. The real
        # directory screenshots and lookup responses never enter this process.
        for filename in ["marks.eqr", "request-0.eqr", "request-1.eqr", "jobs.jsonl"]:
            private[filename] = (root / filename).read_bytes()
        for i, entry in enumerate(result):
            source = base / f"{i+1:04d}"
            for field in ("input", "question", "answer"):
                if field not in entry["hashes"]:
                    continue
                stem = {
                    "input": "marks",
                    "question": f"request-{i}",
                    "answer": f"reply-{i}",
                }[field]
                packet = (source / field / "reading.eqr").read_bytes()
                assert c.digest(packet) == entry["hashes"][field]
                files = {stem + ".eqr": packet}
                for layer in ("original", "reading"):
                    files[stem + "-" + layer + ".png"] = (
                        source / field / (layer + ".png")
                    ).read_bytes()
                for name, raw in files.items():
                    assert private.setdefault(name, raw) == raw
        assets = {}
        for name, raw in private.items():
            address = A / "drawings" / name
            if not address.exists():
                c.install(address, lambda out: out.write(raw))
            assets[name] = c.sha(c.check(address, c.digest(raw)))
        return dict(
            rows=result,
            question=c.digest(texts[0]),
            seconds=clock["wall_s"],
            files=assets,
        )
