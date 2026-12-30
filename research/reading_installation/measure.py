"""Exercise installed article commands, with real relative filenames and no checkout in cwd."""

from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import unicodedata
import json

from research.visual_dialogue import common as c


A = c.BASE / "reading-installation"
W = c.HOME / "reading-installation"
D = c.BASE / "printed-lines"
PLAN = "39f0471629b48507fbd6bba56ef58fa36fb2ca99fd3effe638c2520fd95d339e"
QUESTIONS = "0f9a6d83a12596563a9dc2ef644ec876f1b3137891d4c9c89e88084310586e5a"
WHOLE = "3bf26ce55e9a58f480750b6b266ebd7e245098e3709c2468de716ce8704fb996"
FILES = [
    "../ImagizedLanguageModel/artifacts/puro_2b_sources/puro-2b-v2.pdf",
    "../ImagizedLanguageModel/artifacts/platonic_representation_sources/paper.pdf",
    ".local/stream-v1/printed-lines/2301.08243.pdf",
]


def normal(s):
    return "".join(
        z for z in c.normalize(unicodedata.normalize("NFKC", s)) if z.isalnum()
    )


def materials():
    question = c.read(D / "questions.json", QUESTIONS)
    assert [d["pages"] for d in question["documents"]] == [63, 37, 17]
    return [
        (doc, c.check(Path(name).resolve(), doc["digest"]))
        for name, doc in zip(FILES, question["documents"], strict=True)
    ]


def launch(command, i, doc, file, b):
    work = W / (command + "-" + str(i))
    work.mkdir(mode=0o700, exist_ok=True)
    execution = Path.home() / ".local" / "bin" / ("ilm-" + command)
    assert (
        execution.is_symlink()
        and execution.resolve() == Path("tools/ilm-local").resolve()
    )
    paper = work / "original paper.pdf"
    if not paper.exists():
        paper.hardlink_to(file)
    assert paper.samefile(file)
    out = "reading results"
    args = [str(execution), paper.name, *doc["prompts"], "--answer", "--out", out]
    if command == "paper":
        args.extend(["--first", "1", "--last", "12"])
    receipt = work / "receipt.json"
    if receipt.exists():
        result = c.read(receipt)
        assert result["args"] == args and result["bindings"] == b
        c.verify(result["files"])
        return result
    assert not (work / out).exists()
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    tic = perf_counter()
    p = subprocess.run(args, capture_output=True, timeout=1200, env=env, cwd=work)
    elapsed = perf_counter() - tic
    (work / "stdout").write_bytes(p.stdout)
    (work / "stderr").write_bytes(p.stderr)
    if p.returncode:
        raise RuntimeError(
            f"{command} on paper {i} exited {p.returncode}. See private stderr."
        )
    data = list(map(json.loads, p.stdout.splitlines()))
    assert len(data) == 9 and data[0]["pages"] == doc["pages"]
    limit = doc["pages"] if command == "search" else 12
    assert [s["page"] for s in data[0]["sheets"]] == list(range(1, limit + 1))
    manifest = [work / "stdout", work / "stderr"]
    records = []
    for j, entry in enumerate(data[1:]):
        relative = out + f"/q{j+1:03}"
        path = work / relative
        # The installed command returns the caller's original path made
        # absolute before loading the weights. Check the actual directory.
        assert Path(entry["output"]) == path.absolute()
        assert Path(entry["output"]).samefile(path)
        manifest.append(path / "reading.json")
        r = c.read(manifest[-1])
        assert set(z.name for z in path.iterdir()) == set(r["hashes"]) | {
            "reading.json"
        }
        for k, v in r["hashes"].items():
            assert Path(k).name == k
            c.check(path / k, v)
        hits = [{k: h[k] for k in ("page", "field", "rectangle")} for h in r["hits"]]
        assert hits == entry.get("passages", entry.get("places"))
        assert all(1 <= x["page"] <= limit for x in hits)
        reply = r.get("reply")
        text = reply["proposed"]["text"] if reply else None
        assert text == entry["short"]
        records.append(
            dict(
                document=i,
                index=j,
                reply=text,
                hash=r["hashes"],
                addresses=hits,
                kind=reply["source"] if reply else None,
            )
        )
    result = dict(
        args=args,
        elapsed=elapsed,
        scope=limit,
        records=records,
        files=c.pins(manifest),
        bindings=b,
    )
    c.save(receipt, result)
    print(command, i, limit, round(elapsed, 2), flush=True)
    return result


def replay(row, prior):
    before = prior["record"]
    assert before and prior["error"] is None
    loc = [{k: h[k] for k in ("page", "field", "rectangle")} for h in before["hits"]]
    text = before["reply"]["proposed"]["text"] if before.get("reply") else None
    required = ("original.eqg", "answer.eqg", "original.png", "answer.png")
    keys = [
        k
        for k in set(before["hashes"]) | set(row["hash"])
        if k.endswith(".eqg") or k in required
    ]
    return dict(
        same_positions=loc == row["addresses"],
        same_glyphs=all(row["hash"].get(k) == before["hashes"].get(k) for k in keys),
        same_answer=row["reply"] == text,
        compared=len(keys),
    )


def evaluate(row, entry):
    aliases, pages = entry
    text = row["reply"]
    ranking = [r["page"] for r in row["addresses"]]
    first = bool(ranking) and ranking[0] in pages
    hit = text is not None and normal(text) in set(map(normal, aliases))
    return dict(
        n=1,
        complete=int(text is not None),
        first=int(first),
        first_five=int(bool(set(ranking).intersection(pages))),
        exact=int(hit),
        joint=int(hit and first),
    )


def main(pin):
    assert __debug__ and pin == PLAN
    os.umask(0o077)
    t = c.start()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "-1")
    assert not (A / "result.json").exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert not W.is_symlink() and not W.stat().st_mode & 0o077
    b = c.pins(
        [
            c.check(A / "protocol.md", pin),
            "research/reading_installation/measure.py",
            "tools/ilm-local",
            "tools/reader_entry.py",
            "equisymbol/paper_search.py",
            "equisymbol/paper_packets.py",
            "equisymbol/paper_reader.py",
            "equisymbol/long_paper.py",
            "research/visual_dialogue/common.py",
            "research/printed_lines/actual.py",
            c.check(D / "questions.json", QUESTIONS),
            c.check(D / "whole.json", WHOLE),
        ]
    )
    sources = materials()
    responses = {}
    files = {}
    # No score or answer-key access until both commands have returned.
    for k in ("search", "paper"):
        responses[k] = []
        for i, (doc, path) in enumerate(sources):
            trial = launch(k, i, doc, path, b)
            responses[k].append(trial)
            addr = k + "-" + str(i) + "/receipt.json"
            files[addr] = c.sha(W / addr)
    prior = c.read(D / "whole.json", WHOLE)
    old = {
        (d["source"], d["index"]): d
        for d in c.consume(
            c.HOME / "printed-lines/whole.jsonl.gz", prior["files"]["whole.jsonl.gz"]
        )
        if d["kind"] == "typed"
    }
    assert len(old) == 24
    questions = c.read(D / "questions.json", QUESTIONS)
    key = c.read(c.HOME / "printed-lines/pilot-key.json", questions["key_sha256"])
    scores = {}
    joined = []
    match = []
    for k, trials in responses.items():
        events = []
        for i, run in enumerate(trials):
            subtotal = Counter()
            for j, row in enumerate(run["records"]):
                doc = sources[i][0]
                assert row["document"] == i and row["index"] == j
                if k == "search":
                    frozen = old[doc["digest"], j]
                    assert frozen["question"] == c.digest(doc["prompts"][j])
                    same = replay(row, frozen)
                    match.append(same)
                else:
                    same = None
                point = evaluate(row, key[i][j])
                subtotal.update(point)
                joined.append(dict(command=k, file=i, index=j, points=point, same=same))
            events.append(
                dict(score=dict(subtotal), elapsed=run["elapsed"], pages=run["scope"])
            )
        total = Counter()
        for z in events:
            total.update(z["score"])
        assert total["n"] == 24
        scores[k] = dict(
            by_paper=events, score=dict(total), wall_s=sum(z["elapsed"] for z in events)
        )
    assert len(match) == 24 and len(joined) == 48
    closed = {k: sum(v[k] for v in match) for k in match[0]}
    verified = all(
        closed[k] == 24 for k in ("same_positions", "same_glyphs", "same_answer")
    )
    files["decisions.jsonl.gz"] = c.rows(W / "decisions.jsonl.gz", joined)
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    out = c.save(
        A / "result.json",
        dict(
            stage="result",
            bindings=b,
            files=files,
            comparison=closed,
            verified=verified,
            runs=6,
            questions=24,
            commands=scores,
            cost=cost,
            scope="Elapsed process time includes the installed commands. Parent memory values exclude child systemd scopes.",
        ),
    )
    print("result", out, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
