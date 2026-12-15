"""Replay the first original page in each assessment split in a fresh wheel.

Measure the CLI once and replay all 32 conditions of the first subject on the
cached page. Keep every named input, each box and each visual response private.
"""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import sys
import fitz

from research import ilm_pair_pages as data, emit_ilm_pairs as emit
from research.ilm_biography_data import check, sha, read, write, unpack
from research.check_ilm_distribution import spawn, PY

WEIGHT = "7a4f31ab5dde1b994dc6f78b42c8005763ade49c2e097549c2c2220c9cd61703"
WHEEL = "e2af2e1d83362f5fa70e3701a5ea7b2743fcdbc146c2b1ff4e446e55aa80eab0"
ORIGINAL = "1e6f99fb98459a7c08979f9e964099c4c342164bfb0a48e9ff97c1777ee07e34"
SCORES = "b73b49b87099bfcfa0b711d5de4d6a4a510d020772596d386726c16b93a7fe18"
RECOUNT = "3498bd17d9c9fbf17b6fa8dba25e434ad9ece270a5b4cb7d7f1646ef68152333"
MODEL = Path("models/glyph-stream/pairs/independent.safetensors")
DEST = data.PUBLIC / "installation.json"

READ = r"""
from pathlib import Path
import sys,site,hashlib,time,json
sys.path[:0]=[sys.argv[1],site.getusersitepackages()]
from equisymbol.read_pairs import main
sys.argv=["read_pairs","--camera","adjusted-phase","--independent","--model","model.safetensors",
          "--sha256",sys.argv[2],"--source-image","page.png","--question-file","question.txt","--output","single"]
main()
"""
CACHE = r"""
from pathlib import Path
import sys,site,hashlib,time,json,torch
torch.set_num_threads(1)
sys.path[:0]=[sys.argv[1],site.getusersitepackages()]
from equisymbol.radial.ilm.read_pairs import Reader,export,camera
t=time.perf_counter()
reader=Reader.load("model.safetensors",sys.argv[2],layer=camera("adjusted-phase"))
start=time.perf_counter()
page=reader.page(Path("page.png").read_bytes())
questions=json.loads(Path("questions.json").read_bytes())
read=time.perf_counter()
reports=page.many(questions,together=False)
stop=time.perf_counter()
records=[export(page.tape,r)[0] for r in reports]
print(json.dumps(dict(items=records,restore=start-t,prepare=read-start,ask=stop-read,serialize=time.perf_counter()-stop)))
"""


def run(file):
    t = data.optics.begin()
    result = read(data.PUBLIC / "result.json")
    check(
        not DEST.exists()
        and sha(file) == WHEEL
        and sha(MODEL) == WEIGHT
        and sha(emit.FINAL) == ORIGINAL,
        "package",
    )
    check(
        sha(data.PUBLIC / "result.json") == SCORES and sha(data.PUBLIC / "recount.json") == RECOUNT,
        "independent results",
    )
    check(result["decision"]["preferred"] == "independent/independent", "release exact reference")
    raw = emit.verified(ORIGINAL)
    out = {}
    with TemporaryDirectory() as folder, fitz.open(data.source.BOOK) as pdf:
        path = Path(folder)
        root = path / "installed"
        spawn(
            [
                *PY,
                "-m",
                "pip",
                "install",
                "--no-compile",
                "--no-deps",
                "--no-index",
                "--target",
                str(root),
                str(file.resolve()),
            ],
            folder,
        )
        for split in emit.VIEWS:
            dest = path / split
            dest.mkdir()
            os.symlink(MODEL.resolve(), dest / "model.safetensors")
            day, observations = data.load(raw["config"]["streams"], split)
            first = observations[0]
            original = next(data.source.inputs(day["config"]["data"], split))
            baseline = next(unpack(emit.path(split)))
            check(original["page"] == first["page"] == baseline["page"], "frozen order")
            page = data.optics.original(pdf[first["page"] - 1]).convert("RGBA")
            check(data.optics.digest(page.tobytes()) == first["photo"], "source pixels")
            page.save(dest / "page.png")
            queries = [q for _, _, _, q in data.questions(original["cases"][0], False)]
            (dest / "question.txt").write_text(queries[0], encoding="utf8")
            (dest / "questions.json").write_text(json.dumps(queries))

            def evaluate(code):
                return json.loads(spawn([*PY, "-", str(root), WEIGHT], dest, stdin=code.encode()))

            stamp = perf_counter()
            a = evaluate(READ)
            cold = perf_counter() - stamp
            b = evaluate(CACHE)
            items = b.pop("items")
            check(len(items) == len(queries) == 32, "all views")
            error = 0.0
            count = 0
            for i, r in enumerate([a, *items]):
                request = first["queries"][max(0, i - 1)]
                check(r["question"] == request["query"] and r["multiplier"] == 1.0, "input")
                ref = baseline["answers"][request["query"]]["independent/independent"]
                for j, k in enumerate(("answer", "companion")):
                    rec = r[k]
                    pos = ref["positions"][j]
                    check(
                        rec["position"] == (None if pos < 0 else [pos // 32, pos % 32 + 1]),
                        "same decision",
                    )
                    if pos < 0:
                        check(rec["status"] == "refused", "refusal status")
                    else:
                        old = baseline["cells"][str(pos)]
                        check(
                            r["files"][k + ".png"] in old["frames"] and rec["visual"] == old["visual"],
                            "output pixels",
                        )
                        count += 1
                    error = max(
                        error,
                        abs(rec["marginal"] - ref["probabilities"][j]),
                        abs(rec["refusal"] - ref["absence"][j]),
                    )
            check(error < 0.001, "score consistency")
            out[split] = dict(
                source=first["photo"],
                first=first["queries"][0]["query"],
                decisions=len(items) + 1,
                returned=count,
                score_drift=error,
                cli=cold,
                cli_files=a["files"],
                cache=b,
            )
            print(split, cold, count, error, flush=True)
    write(
        DEST,
        dict(
            code=sha(Path(__file__)),
            wheel=WHEEL,
            model=WEIGHT,
            release=ORIGINAL,
            score=SCORES,
            check=RECOUNT,
            splits=out,
            cost=data.optics.cost(t),
        ),
    )
    print(sha(DEST))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
