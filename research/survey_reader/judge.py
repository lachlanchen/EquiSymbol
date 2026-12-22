"""Re-read the protected output paths. Join answer keys only after the complete comparison."""

from __future__ import annotations
import sys
from collections import Counter
from statistics import median
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from equisymbol.visual_dialogue import reading, exchange, ink
from . import study as s, host
from .study import c

CHOICES = ("printed", "conventional", "crossed")
SINGLE = ("first", "detail", "different")


def reopen(root, entry):
    path = root / "output" / entry["path"]
    manifest = c.read(path / "reply.json", entry["manifest"])
    for name, sha in manifest["files"].items():
        c.check(path / name, sha)
    assert manifest["files"]["answer.eqg"] == entry["answer"]
    reply = reading.Carrier.receive(
        reading.lexicon(), (path / "answer.eqg").read_bytes()
    )
    assert not reply.corrections
    text = None if reply.unidentified else "".join(reply.characters)
    row = dict(
        text=text,
        answer=entry["answer"],
        png=manifest["files"]["answer.png"],
        marks=len(reply.ink),
        time_s=entry["seconds"],
        save_check_s=entry["save_check_s"],
    )
    if manifest.get("task") == "selection":
        assert reading.folder(path / "answer").glyphs == reply.ink
        assert text == manifest["option_text"]
        cmd = reading.take(
            reading.opaque((path / "command.eqg").read_bytes())
        ).spelling()
        i = "ABCD".index(cmd)
        assert len(cmd) == 1 and manifest["index"] == i
        assert reading.folder(path / ("option-" + str(i))).glyphs == reply.ink
        arms = manifest["method"]
        raw = np.array([o["utilities"] for o in manifest["raw"]])
        if arms == "printed":
            observed = raw[0]
        else:
            permutation = [0, 2, 3, 1] if arms == "crossed" else list(range(4))
            if raw.shape != (4, 4):
                raise ValueError("Incomplete menu views")
            centered = raw - raw.mean(-1, keepdims=True)
            observed = np.mean(
                [
                    [v[j ^ r] for j in range(4)]
                    for r, v in zip(permutation, centered, strict=True)
                ],
                axis=0,
            )
        assert (
            np.allclose(observed, manifest["scores"], rtol=0, atol=1e-9)
            and np.argmax(observed) == i
        )
        assert ink.visual_hash(
            reading.folder(path / "answer").picture()
        ) == ink.visual_hash(ink.photo((path / "answer.png").read_bytes()))
        row.update(index=i, command=cmd, views=len(raw))
    else:
        assert text == manifest["text"]
        assert manifest["answer"]["visible"] == reply.ink.fingerprint
        assert exchange.preview(reply.ink) == (path / "answer.png").read_bytes()
        raw = reading.opaque((path / "decisions.eqg").read_bytes())
        assert raw.fingerprint == manifest["answer"]["raw"]
        stop = manifest["stop"]
        finished = stop in ("stop", "close") and text is not None
        assert finished == manifest["complete"]
        row.update(
            stop=stop,
            complete=finished,
            steps=len(manifest["answer"]["feedback"]),
            visible=reply.ink.fingerprint,
            raw=raw.fingerprint,
            printed=manifest.get("printed"),
        )
        if "trace" in manifest:
            d = manifest["trace"]["choice"]
            row.update(final=d["final"], next_view=d["action"], adopt=d["accept"])
            assert manifest["trace"][d["final"]]["answer"] == manifest["answer"]
    return row, path


def public(proj, file, key):
    dest = proj / key
    dest.parent.mkdir(exist_ok=True, parents=True)
    c.install(dest, lambda fd: fd.write(file.read_bytes()))
    assert c.sha(file) == c.sha(dest)


def publish(source, folder):
    if folder.exists():
        raise FileExistsError(folder)
    files = {}
    for p in source.rglob("*"):
        if p.is_file():
            p.chmod(0o644)
            files[str(p.relative_to(source))] = c.sha(p)
        else:
            p.chmod(0o755)
    source.chmod(0o755)
    source.rename(folder)
    return files


def evaluate(raw, root, stage, target):
    parts = SINGLE + CHOICES if stage == "fixed" else ("adaptive",)
    sources, options = s.rows()
    checks = {}
    for key, info in (raw["plain"] | raw["checks"]).items():
        checks[key], directory = reopen(root, info)
        for name in ("answer.eqg", "answer.png"):
            public(target, directory / name, "checks/" + key + "/" + name)
    rebuilt = []
    for item in sources:
        tag = "%02d" % item["id"]
        entry = raw["issued"][tag]
        actual = {}
        for method in parts:
            data, folder = reopen(root, entry[method])
            page = raw["pages"][item["donor" if method == "different" else "source"]]
            assert (
                ink.visual_hash(reading.folder(folder / "page").picture())
                == page["pixels"]
            )
            assert (
                reading.folder(folder / "question").glyphs
                == reading.take(item["question"]).glyphs
            )
            if method in CHOICES:
                for j, word in enumerate(options[tag]):
                    assert (
                        reading.folder(folder / ("option-" + str(j))).glyphs
                        == reading.take(word).glyphs
                    )
                assert data["text"] == options[tag][data["index"]]
            elif method == "adaptive":
                assert data["next_view"] in ("first", "detail", "local")
            else:
                assert data["final"] == ("first" if method == "different" else method)
            for suffix in (".eqg", ".png"):
                public(
                    target, folder / ("answer" + suffix), tag + "/" + method + suffix
                )
            actual[method] = data
        rebuilt.append(dict(id=item["id"], source=item["source"], answers=actual))
    key = c.read(s.A / "targets.json", s.SCORE)
    outcomes(choices=options, rebuilt=rebuilt, key=key)
    return parts, checks, rebuilt


def outcomes(*, choices, rebuilt, key):
    for case, gold in zip(rebuilt, key, strict=True):
        assert int(case["id"]) == gold["id"]
        assert choices["%02d" % case["id"]][gold["option"]] == gold["expected"]
        for method, answer in case["answers"].items():
            if method in CHOICES:
                answer["correct"] = answer["index"] == gold["option"]
            else:
                answer["correct"] = bool(
                    answer["complete"]
                    and c.normalize(answer["text"]) == c.normalize(gold["expected"])
                )
        case["expected"] = gold["expected"]


def sameness(a, b):
    return {
        k: a[k] == b[k] for k in ("answer", "png", "text", "raw", "stop", "printed")
    }


def performance(cases, m):
    samples = [row["answers"][m] for row in cases]
    return dict(
        n=len(samples),
        hits=sum(q["correct"] for q in samples),
        english=sum(q["correct"] for q in samples[::2]),
        chinese=sum(q["correct"] for q in samples[1::2]),
        median_s=median(q["time_s"] for q in samples),
        total_s=sum(q["time_s"] for q in samples),
    )


def movements(cases, m, k):
    counts = Counter()
    first = {}
    for row in cases:
        a, z = (row["answers"][j] for j in (m, k))
        label = (
            ("gain" if a["correct"] else "loss")
            if a["correct"] != z["correct"]
            else ("both" if a["correct"] else "neither")
        )
        counts[label] += 1
        first.setdefault(label, row["id"])
        if a["answer"] != z["answer"]:
            counts["changed"] += 1
            first.setdefault("changed", row["id"])
    return dict(counts=counts, first=first)


def main(stage, pin):
    if stage not in ("fixed", "adaptive"):
        raise ValueError(stage)
    label = "result" if stage == "fixed" else "comparison"
    t = s.start(label, False)
    closure, b = s.load(stage, pin)
    archive = s.W / stage
    raw = s.ledger(stage, closure["ledger"])
    assert host.verify(archive, stage) == (closure["ledger"], closure["population"])
    base = s.A / ("examples" if stage == "fixed" else "decisions")
    with TemporaryDirectory(dir=s.A) as tmp:
        parked = Path(tmp) / "inspected"
        modes, checks, cases = evaluate(raw, archive, stage, parked)
        b |= c.pins([s.R / "judge.py", s.A / "targets.json"])
        info = {k: performance(cases, k) for k in modes}
        repeated = dict(before_after=sameness(checks["before"], checks["after"]))
        if stage == "fixed":
            start = cases[0]["answers"]["first"]
            for f in ("tokens", "glyphs", "picture", "placed"):
                repeated[f] = sameness(start, checks[f])
            transitions = {
                "detail_first": movements(cases, "detail", "first"),
                "first_exchanged": movements(cases, "first", "different"),
                "crossed_conventional": movements(cases, "crossed", "conventional"),
            }
        else:
            prior, db = s.load("result", closure["dependencies"][0])
            b |= db
            for new, old in zip(cases, prior["cases"], strict=True):
                assert (new["id"], new["expected"]) == (old["id"], old["expected"])
                new["answers"].update(old["answers"])
            transitions = {
                k: movements(cases, "adaptive", k) for k in ("first", "detail")
            }
        passed = all(all(test.values()) for test in repeated.values())
        files = publish(parked, base)
    print(info, repeated, flush=True)
    s.save(
        label,
        t,
        b,
        phase=pin,
        totals=info,
        checks=checks,
        parity=repeated,
        matched=passed,
        cases=cases,
        movements=transitions,
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
