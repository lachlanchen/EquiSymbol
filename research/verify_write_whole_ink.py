"""Read back the same marks by approximate classification and by exact image equality."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from radial import write_whole_ink as app
from radial.answer_page import dumps, loads
from radial.stream_ink_sheet import unpack
from research import verify_write_cursive as previous, score_stream_whole_ink as grade
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

PLAN = "20f1a856ff2451c1c546c3328a8207849acd329dba5f8cf32aa84d3fa74e609a"
PUBLIC = grade.ROOT / "interface"
OUT = PUBLIC / "examples"


def verify(calls):
    raw, a, e = calls["bare"]
    assert raw["readout"] is None and calls["wire"][0]["readout"] is None
    assert not raw["optical_weights"]
    for row, answer, bounds in calls.values():
        assert (answer, bounds) == (a, e)
        for name in ("weights", "end", "lookup", "events", "sha256", "layout", "glyphs"):
            assert row[name] == raw[name], name
    assert calls["optical"][0]["readout"]["method"] == "optical"
    assert calls["unique"][0]["readout"]["method"] == "unique"
    return raw, a


def case(base, fit, q, p, expected, joint):
    base.mkdir()

    def send(tag, options):
        dest = base / tag
        cmd = [
            sys.executable,
            "-m",
            "radial.write_whole_ink",
            "--fit",
            fit,
            "--output",
            str(dest),
            "--limit",
            "128",
            "--packet",
            *options,
        ]
        out = json.loads(subprocess.check_output(cmd))
        result = previous.check_values(dest)
        row = result[0]
        assert all(row[k] == v for k, v in out.items())
        assert row["fit"] == fit
        return result

    pair = ["--question", q, "--source", p]
    reads = [*pair, "--read", "--qwen-output"]
    raw = send("bare", pair)
    wires = []
    for name in ("question", "source"):
        im = unpack((base / "bare" / (name + ".html")).read_bytes()).strip_labels()
        f = base / (name + ".eqg")
        f.write_bytes(dumps(joint.encode(im)))
        assert joint.read(loads(f.read_bytes(), joint)).cells.strip_labels() == im
        wires += ["--" + name + "-stream", str(f)]
    calls = dict(
        bare=raw,
        wire=send("wire", wires),
        optical=send("optical", reads),
        unique=send("unique", [*reads, "--unique"]),
    )
    ref, answer = verify(calls)
    for k in ("question", "source"):
        group = [unpack((base / name / (k + ".html")).read_bytes()).strip_labels() for name in calls]
        assert group == [group[0]] * 4
    result = {}
    for role in ("optical", "unique"):
        r = calls[role][0]
        s = r["readout"]["text"]
        result[role] = dict(complete=bool(s), text=s, correct=s == expected and r["end"] == "eos")
    return dict(
        expected=expected,
        stop=ref["end"],
        count=len(answer),
        fingerprint=ref["sha256"],
        reports=result,
        seconds={k: v[0]["seconds"]["total"] for k, v in calls.items()},
    )


def main(fit, score):
    cg = cpu()
    start = perf_counter()
    if (
        OUT.exists()
        or not __debug__
        or sha(PUBLIC / "plan.md") != PLAN
        or sha(grade.TARGET) != score
        or sha(grade.ROOT / "fit.json") != fit
        or read(grade.TARGET)["bindings"]["fit"] != fit
    ):
        raise ValueError("Need frozen grade and trained whole-picture writer")
    joint = app.Surface("trained").symbols
    panels = {}
    with TemporaryDirectory(dir=PUBLIC) as tmp:
        d = Path(tmp) / "examples"
        d.mkdir()
        for language, (q, p, a, b) in previous.CASES.items():
            assert p.count(a) == 1 and p.count(b) == 1 and "\ufffd" not in p
            swap = p.replace(a, "\ufffd").replace(b, a).replace("\ufffd", b)
            x = case(d / (language + "-intact"), fit, q, p, a, joint)
            y = case(d / (language + "-swapped"), fit, q, swap, b, joint)
            panels[language] = dict(change=x["fingerprint"] != y["fingerprint"], intact=x, swapped=y)
        all_cases = [v[k] for v in panels.values() for k in ("intact", "swapped")]
        stats = {
            r: {m: sum(case["reports"][r][m] for case in all_cases) for m in ("complete", "correct")}
            for r in ("optical", "unique")
        }
        files = {str(p.relative_to(d)): sha(p) for p in sorted(d.rglob("*")) if p.is_file()}
        scripts = {k: sha(k) for k in [__file__, previous.__file__, app.__file__]}
        scripts = {Path(k).name: v for k, v in scripts.items()}
        cost = receipt(cg, start)
        assert not cost["swap_bytes"] and cost["seconds"] < 5400
        write(
            d / "result.json",
            dict(
                fit=fit,
                score=score,
                plan=PLAN,
                panels=panels,
                stats=stats,
                files=files,
                scripts=scripts,
                cost=cost,
            ),
        )
        d.rename(OUT)
    print(sha(OUT / "result.json"), stats)


if __name__ == "__main__":
    main(*sys.argv[1:])
