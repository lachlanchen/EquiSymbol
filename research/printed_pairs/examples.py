"""Run four authored exchanges through both modes and reopen the actual frames."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import argparse
import os
import json
import subprocess
import sys

import torch
from equisymbol import photographs
from radial.stream_folio import Folio
from radial import stream_symbols as codes
from research.reading_confirmation.reserve import printer, old
from research.stream_legend import write, sha
from research.glyph_law.inputs import bounds, receipt
from research.printed_pairs import sources as s

CASES = [
    (
        "en",
        "Asha left the blue coat in the library. She carried the red scarf to the garden.",
        ("Where did Asha leave the blue coat?", "Where did she take the red scarf?"),
    ),
    ("zh", "周六小陈坐火车去了南京。小徐坐飞机去了北京。", ("小陈去了哪里？", "小徐去了哪里？")),
]
MODEL = "93ca2c688c1c233b5423ff34fb0513e1e3acf10325d006782480fd47bc0a15fc"


def inspect(path):
    r = json.loads((path / "result.json").read_bytes())
    y = r["answer"]
    assert set(r["files"]) == {p.name for p in path.iterdir() if p.name != "result.json"}
    for k, v in r["files"].items():
        assert sha(path / k) == v

    def reopen(info):
        x = Folio.join((path / k).read_bytes() for k in info["frames"])
        assert len(x) == info["count"] and x.fingerprint == info["fingerprint"]
        return x

    left, right = y["start"], y["end"]
    assert 0 <= left < right <= r["page"]["observed"]["count"]
    assert y["boxes"] == r["page"]["boxes"][left:right]
    for name in ("observed", "working"):
        assert len(reopen(r["question"][name])) == len(r["question"]["boxes"])
        assert reopen(r["page"][name]).cells[left:right] == reopen(y[name]).cells
    w = y["spelling"]
    if w.get("field"):
        packet = codes.decode((path / w["field"]).read_bytes())
        assert list(packet.ids) == w["tokens"] and w["text"]
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert __debug__ and sha(args.manifest) == MODEL
    os.umask(0o077)
    started = perf_counter()
    cpu = bounds(4, False)
    folder = args.output
    folder.mkdir()
    torch.set_num_threads(1)
    model = photographs.System.load(args.manifest, MODEL, device="cpu")
    calls = []
    for lang, body, questions in CASES:
        here = folder / lang
        here.mkdir()
        page = here / "page.png"
        page.write_bytes(old.encode(printer(lang, "sans").print(body)[0], "clean"))
        for j, q in enumerate(questions):
            question = here / f"question-{j+1}.jpg"
            question.write_bytes(old.encode(printer(lang, "serif").print(q)[0], "jpeg"))
            assert question.read_bytes()[:2] == bytes.fromhex("ffd8")
            for mode in ("point", "paired"):
                key = f"{lang}/{mode}-{j+1}"
                archive, record = photographs.examine(
                    model, question.read_bytes(), page.read_bytes(), mode=mode, codes=True
                )
                archive.commit(folder / key, dict(record, manifest=MODEL))
                fresh = inspect(folder / key)
                y = fresh["answer"]
                checks = dict(
                    name=key,
                    files=fresh["files"],
                    region=[y["start"], y["end"]],
                    query=sha(question),
                    page=sha(page),
                    frames=[y[k]["fingerprint"] for k in ("observed", "working")],
                    spelling=y["spelling"]["text"],
                )
                if j == 0:
                    with TemporaryDirectory() as tmp:
                        out = Path(tmp) / "example"
                        subprocess.run(
                            [
                                sys.executable,
                                "-m",
                                "equisymbol.photographs",
                                str(question),
                                str(page),
                                "--manifest",
                                str(args.manifest),
                                "--sha256",
                                MODEL,
                                "--mode",
                                mode,
                                "--codes",
                                "--output",
                                str(out),
                            ],
                            check=True,
                        )
                        replay = inspect(out)
                        assert replay == fresh | {"response_seconds": replay["response_seconds"]}
                        checks["subprocess"] = True
                calls.append(checks)
    stamps = {
        k: sha(k)
        for k in (
            "equisymbol/photographs.py",
            "equisymbol/field.py",
            "equisymbol/printed_pairs.py",
            "equisymbol/printed_pairs.cpp",
            "research/printed_pairs/examples.py",
        )
    }
    evidence = folder / "checks.json"
    write(
        evidence,
        dict(manifest=MODEL, inputs=s.PLAN, checks=calls, code=stamps, cost=receipt(cpu, started)),
    )
    print(sha(evidence), flush=True)


if __name__ == "__main__":
    main()
