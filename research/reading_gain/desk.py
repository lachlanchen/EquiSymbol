"""Use an isolated installation with and without the twenty merged gains."""

from __future__ import annotations

import os
import re
from pathlib import Path
import sys
import subprocess
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

from research.survey_reader import study as survey
from research.follow_ink import machine
from research.sightline import checkout

from . import study as s
from .study import c

LIST = Path("reading-gain-files.txt")
NOTE = s.A / "desk.md"
ROOT = s.W / "desk"
ROUTES = ("pictured", "typed")
ARMS = ("original", "gain")


def requests():
    q, _ = survey.rows()
    jobs = [
        {k: v for k, v in e.items() if k in ("question", "id", "source")} for e in q
    ]
    ordinary = re.findall(r"^\* “(.+)”$", NOTE.read_text(), re.M)
    if len(ordinary) != 8 or len(set(ordinary)) != 8:
        raise ValueError("Expected the fixed bilingual desk questions")
    return dict(questions=jobs, ordinary=ordinary)


def install(root):
    paths = checkout.list_files(LIST.read_text())
    assert all(
        not f.is_relative_to(s.A)
        and not f.is_relative_to(survey.A)
        and not f.is_relative_to(s.R)
        and not f.is_relative_to(survey.R)
        for f in paths
    )
    wanted = list(map(str, paths))

    def git(*params):
        return subprocess.check_output(["git", *params], text=True)

    head = git("rev-parse", "HEAD").strip()
    tree = {
        name: meta.split()[2]
        for meta, name in (
            x.split("\t", 1)
            for x in git("ls-tree", "-r", head, "--", *wanted).splitlines()
        )
    }
    assert (
        set(wanted) == set(tree)
        and [tree[k] for k in wanted] == git("hash-object", "--", *wanted).splitlines()
    )
    for f in paths:
        assert f.is_file() and not f.is_symlink()
        dst = root / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(f, dst)
    return dict(
        commit=head,
        count=len(paths),
        bytes=sum(f.stat().st_size for f in paths),
        files=c.pins(paths),
    )


def closure(root):
    ledger = c.read(root / "run.json")
    assert c.read(root / "requests.json", ledger["requests"]) == requests()
    assert ledger["allocated"] < 22 << 30 and set(ledger["runs"]) == set(ARMS)
    from equisymbol.gain_release import SHA256

    pins = {"gain": SHA256}
    files = 0
    entries = [ledger["repeat"]]
    for arm in ARMS:
        data = ledger["runs"][arm]
        assert data["about"]["arm"] == arm and data["about"][
            "adapter_sha256"
        ] == pins.get(arm)
        expected = [
            f"{topic}/{i:02}/{route}"
            for topic, n in (("chart", 16), ("ordinary", 8))
            for i in range(1, n + 1)
            for route in ROUTES
        ]
        answers = data["answers"]
        src = next(
            (
                k
                for k in expected
                if k.startswith("ordinary/")
                and answers[k]["complete"]
                and answers[k]["marks"]
            ),
            None,
        )
        assert src == data["copy_of"]
        if src is not None:
            expected.extend(["copy/answer.eqg", "copy/answer.png"])
            for suffix, field in (("answer.eqg", "answer"), ("answer.png", "png")):
                assert answers["copy/" + suffix]["page"] == answers[src][field]
        assert set(answers) == set(expected)
        for k, d in answers.items():
            assert d["path"] == arm + "/" + k
            assert d["route"] == ("readback" if k.endswith("/typed") else "vision")
            if k.startswith("chart/"):
                page = survey.ORDER[(int(k.split("/")[1]) - 1) // 4]
                assert d["page"] == survey.PAGES[page]
            if not k.startswith("copy/"):
                assert (
                    d["question"] == answers[k.rsplit("/", 1)[0] + "/typed"]["question"]
                )
            entries.append(d)
    assert len(set(v["path"] for v in entries)) == len(entries)
    for d in entries:
        folder = root / "output" / d["path"]
        reply = c.read(folder / "reply.json", d["manifest"])
        for f, pin in reply["files"].items():
            c.check(folder / f, pin)
            files += 1
        for f, key in (
            ("answer.eqg", "answer"),
            ("answer.png", "png"),
            ("decisions.eqg", "raw"),
            ("question/glyphs.eqg", "question"),
        ):
            assert reply["files"][f] == d[key]
        assert len(reply["answer"]["feedback"]) == d["steps"] > 0 and d["path"] != "."
        assert reply["path"] == d["route"] and reply["complete"] == d["complete"]
    assert (
        entries[0]["manifest"]
        == ledger["runs"]["original"]["answers"]["ordinary/01/pictured"]["manifest"]
    )
    status = {k: ledger[k] for k in ("allocated", "reserved", "load_s", "service_s")}
    return dict(
        **status, ledger=c.sha(root / "run.json"), calls=len(entries), files=files
    )


def main(recount, plan, previous):
    t = s.begin("desk", True)
    if os.getenv("CUDA_VISIBLE_DEVICES") != "0" or ROOT.exists():
        raise RuntimeError("Check the release destination and device")
    c.check(NOTE, plan)
    prior = s.read("recount", recount)
    assert prior["passed"] and prior["added"] == 13271
    result = s.read("result", prior["result"])
    fit = s.read("fit", result["fit"])
    from equisymbol.gain_release import SHA256, ORIGIN

    assert fit["weights"] == SHA256 and fit["base"] == ORIGIN
    c.check(s.FILE, SHA256)
    _, orig = survey.load("result", previous)
    b = (
        s.bind(
            NOTE,
            s.path("recount"),
            s.path("result"),
            s.path("fit"),
            s.R / "desk.py",
            s.R / "operate.py",
            survey.R / "study.py",
            "research/sightline/checkout.py",
            "research/follow_ink/machine.py",
        )
        | orig
    )
    os.umask(0o077)
    with TemporaryDirectory(dir=c.HOME) as tmp:
        tree = Path(tmp).resolve() / "release"
        bundle = install(tree)
        b |= bundle["files"]
        os.link(s.R / "operate.py", tree / "operate.py")
        setup = checkout.run(tree, "equisymbol.setup_sightline")
        assert setup["result"]["alphabet"] == "linked"
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        for key in ("PYTHONPATH", "EQUISYMBOL_ILM_ROOT"):
            env.pop(key, None)
        work = s.W / ("desk-" + env["INVOCATION_ID"])
        work.mkdir()
        c.save(work / "requests.json", requests())
        for key, sha in survey.PAGES.items():
            dest = work / (key + ".png")
            copyfile(survey.A / "sources" / dest.name, dest)
            c.check(dest, sha)
        c.verify(b)
        start = perf_counter()
        before = machine.sample(0)
        subprocess.run(
            [sys.executable, "-u", "operate.py", str(work)],
            cwd=tree,
            env=env,
            check=True,
            timeout=3300,
        )
        after = machine.sample(0)
        elapsed = perf_counter() - start
        record = closure(work)
        work.rename(ROOT)
    assert c.cost(t)["wall_s"] < 3600
    s.publish(
        "desk",
        t,
        b,
        **record,
        extra_bytes={a: s.trained(a).stat().st_size for a in s.FITS},
        installation=setup,
        bundle={k: v for k, v in bundle.items() if k != "files"},
        gpu=[before, after],
        process_s=elapsed,
        whole_board_j=machine.consumed(before, after),
        recount=recount,
        previous=previous,
        plan=plan,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
