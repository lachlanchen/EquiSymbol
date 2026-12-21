"""Exercise the CPU command on public examples and reuse the exact page stream."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys
from time import perf_counter

from radial.ilm.tokens import vocabulary
from . import replay as r, recount as q

OUT = r.OUT / "examples.json"


def run(out, options, queries, ref):
    command = [
        sys.executable,
        "-m",
        "equisymbol.ask_print",
        *options,
        *queries,
        "--out",
        str(out),
    ]
    start = perf_counter()
    finished = subprocess.run(command, check=True, capture_output=True, text=True)
    elapsed = perf_counter() - start
    info = r.read(out / "index.json")
    assert info["reader"] == r.prior.app.s.READER and info["decision"] is None
    assert [json.loads(x) for x in finished.stdout.splitlines()] == info["replies"]
    answers = []
    for j, (line, earlier) in enumerate(zip(info["replies"], ref, strict=True), 1):
        sub = out / f"{j:03d}"
        rec = r.read(sub / "result.json")
        assert rec["status"] == "proposed" and line["status"] == "proposed"
        hashes = rec["files"]
        assert len(hashes) == 8 and all(r.sha(sub / k) == v for k, v in hashes.items())
        assert all(k in hashes for k in earlier["output_sha256"])
        same = all(rec[k] == earlier[k] for k in ("boxes", "interval", "text")) and all(
            hashes[k] == v for k, v in earlier["output_sha256"].items()
        )
        answers.append(
            dict(
                index=j,
                question_index=earlier["question_index"],
                reader_mode=earlier["mode"],
                metadata=r.sha(sub / "result.json"),
                files=hashes,
                identical=same,
            )
        )
    return dict(output=info, wall_s=elapsed, answers=answers)


def main(pin):
    t = perf_counter()
    root = r.cpu()
    if not __debug__ or OUT.exists() or r.sha(q.OUT) != pin:
        raise ValueError("Check prior release")
    assert r.read(q.OUT)["result"] == r.sha(r.RECORD)
    bound = r.read(r.RECORD)["bindings"]
    assert (
        r.materials(
            bound["protocol"], bound["proof"], bound["control"], bound["recount"]
        )
        == bound
    )
    pages = r.prior.DEMO / "desk"
    cases = r.read(pages / "results.json")
    assert all(r.sha(pages / f) == v for f, v in cases["files"].items())
    index = {(a["id"], a["mode"], a["question_index"]): a for a in cases["cases"]}
    examples = []
    for article in r.read(r.prior.DEMO / "desk-questions.json"):
        key = article["id"]
        first, second, absent = [a["question"] for a in article["items"]]
        original = pages / key
        args = [
            "--question-text",
            first,
            "--question-tokens",
            json.dumps(vocabulary().encode(second)),
            "--question-text",
            absent,
            "--question-image",
            str(original / "question.png"),
        ]
        with TemporaryDirectory() as d:
            live = run(
                Path(d) / "page",
                ["--image", str(original / "page.png")],
                args,
                [index[key, "photo", i] for i in range(3)] + [index[key, "both", 0]],
            )
            # The earlier reader's returned stream of the page is used directly.
            replay = run(
                Path(d) / "stream",
                ["--glyphs", str(original / "page.eqg")],
                args[:4],
                [index[key, "glyph", i] for i in range(2)],
            )
            examples.append(dict(page=key, photo=live, stream=replay))
            print(key, "complete", flush=True)
    all_out = [
        answer
        for item in examples
        for mode in ("photo", "stream")
        for answer in item[mode]["answers"]
    ]
    assert len(all_out) == 24
    r.write(
        OUT,
        dict(
            recount=pin,
            code=r.sha(__file__),
            original=bound["base"]["pilot"],
            calls=8,
            questions=len(all_out),
            same=sum(m["identical"] for m in all_out),
            examples=examples,
            resource=r.receipt(root, t),
        ),
    )
    print("examples", r.sha(OUT), r.read(OUT)["same"])


if __name__ == "__main__":
    main(*sys.argv[1:])
