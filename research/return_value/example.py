"""Export the actual answer streams from the existing public project example."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import os
import sys
from research.paragraph_arithmetic.seal import Pictures
from research.retained_answers.worked import EXPECTED
from . import emit, study as s
from .study import c


def main(pin):
    tick, b = s.begin(
        "example",
        s.path("check"),
        s.path("result"),
        s.path("freeze"),
        *[f for f in (emit.EXAMPLE).glob("*/*") if f.is_file()],
    )
    review = s.read("check", pin)
    outcome = s.read("result", review["result"])
    proof = s.read("freeze", outcome["freeze"])
    assert review["verified"] and proof["verified"] and outcome["verified"]
    raw = [r for r in s.rows(proof, emit.LOG) if r["corpus"] == "report"]
    scored = [r for r in s.rows(outcome, "outcomes.gz") if r["corpus"] == "report"]
    assert len(raw) == len(scored) == 42
    folder = s.A / "worked"
    assert not folder.exists()
    entries = []
    files = {}
    with TemporaryDirectory(dir=s.W) as dest:
        export = Path(dest) / "worked"
        export.mkdir()
        with ZipFile(s.file(proof, emit.INK)) as bank:
            archive = Pictures(bank)
            for r, y, (meta, p, q) in zip(
                raw, scored, emit.old.examples(), strict=True
            ):
                assert meta["corpus"] == r["corpus"] == "report" and p and q
                assert meta["page"] == c.digest(p) and meta["prompt"] == c.digest(q)
                assert all(meta[k] == r[k] for k in meta)
                assert all(y[k] == r[k] for k in ("group", "view", "id", "i"))
                expected = EXPECTED[r["i"]]
                fields = y["fields"]
                for k in s.ARMS:
                    packet = r.get("parts", {}).get(k, {}).get("response")
                    check = fields[k]
                    if packet is None:
                        assert check["packet"] is None and check["status"] in (
                            "failed",
                            "decline",
                        )
                        continue
                    token = packet["output"]
                    archive.check(token)
                    assert (
                        check["text"] == token["text"]
                        and check["packet"] == token["packet"]
                    )
                    check["png"] = token["png"]
                    check["operands"] = [
                        dict(units=z["units"], start=z["start"], stop=z["stop"])
                        for z in packet["operands"]
                    ]
                    for field, ext in (("packet", "eqg"), ("png", "png")):
                        digest = token[field]
                        path = export / (digest + "." + ext)
                        if not path.exists():
                            path.write_bytes(bank.read(digest))
                        dest_file = "worked/" + path.name
                        assert c.sha(path) == digest
                        files[dest_file] = digest
                entries.append(dict(**meta, expected=expected, replies=fields))
        assert files
        os.rename(export, folder)
    for name, expected in files.items():
        c.check(s.A / name, expected)
        (s.A / name).chmod(0o644)
    folder.chmod(0o755)
    s.finish(
        "example",
        tick,
        b,
        check=pin,
        verified=True,
        files=files,
        entries=entries,
        rows=len(entries),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
