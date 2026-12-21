"""Check the installed reader after the independent assessment of both modules."""

from collections import Counter
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory

from research.follow_ink import machine
from research.visual_dialogue import common as c
from research.sightline.checkout import list_files, run as install_module
from . import study as s

PLAN = s.A / "inspection.md"
SMALL = Path("answer-region-files.txt")
DRIVER = s.R / "visit.py"
BEFORE = "What gives the sky its blue color? Answer in a sentence."
AFTER = "What do you see?"
OUT = s.A / "inspection.json"
FILES = s.A / "browser"
SCRATCH = c.HOME / "answer-region"
VOTES = c.BASE / "checked-answers/recount.json"


def checkout(folder):
    paths = list_files(SMALL.read_text())
    if (
        not {SMALL, Path("equisymbol/inspect_answer.py"), s.INK, s.WEIGHT}.issubset(
            paths
        )
        or DRIVER in paths
    ):
        raise ValueError("Incomplete installation")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    listing = subprocess.check_output(
        ["git", "ls-tree", "-r", head, "--", *map(str, paths)], text=True
    )
    tree = {
        file: info.split()[2]
        for line in listing.splitlines()
        for info, file in [line.split("\t", 1)]
    }
    names = list(map(str, paths))
    assert set(tree) == set(names)
    local = subprocess.check_output(
        ["git", "hash-object", "--", *names], text=True
    ).splitlines()
    if [tree[name] for name in names] != local:
        raise ValueError("Different repository contents")
    for src in paths:
        if src.is_symlink() or not src.is_file():
            raise ValueError("Unexpected file type")
        dest = folder / src
        dest.parent.mkdir(exist_ok=True, parents=True)
        os.link(src, dest)
    return dict(
        revision=head,
        files=c.pins(paths),
        bytes=sum(x.stat().st_size for x in paths),
        count=len(paths),
    )


def verify_calls(record):
    calls = record["calls"]
    views = ("photograph", "typed") if len(calls) == 6 else ("photograph",)
    book = {r["id"]: r["answer"] for r in calls}
    assert set(book) == {
        v + "-" + a for v in views for a in ("ink", "original", "answer")
    }
    supported = None
    for v in views:
        counts = Counter(
            (a["hash"], a["text"])
            for k, a in book.items()
            if k.split("-")[0] == v and a["complete"] and (a["text"] or "").strip()
        )
        good = {k for k in counts if counts[k] >= 2}
        supported = good if supported is None else supported & good
    expected = (
        "review"
        if not supported
        else ("crossed" if len(views) == 2 else "one_view_only")
    )
    assert expected == record["status"]
    for d in calls:
        a = d["answer"]
        assert d["witness"] == (a["complete"] and (a["hash"], a["text"]) in supported)
    assert record["selected"] == next((r["id"] for r in calls if r["witness"]), None)


def parity(base, observed):
    expected = base["examples"]
    assert len(observed["rows"]) == 5
    results = {}
    for n, item in enumerate(observed["rows"], 1):
        k = str(n)
        target = expected[k]
        assert item["question"] == base["questions"][n - 1]
        region = item["region"]
        answer = region["answer"]
        old = target["answer"]
        info = target["region"]

        def previous(tail):
            return base["files"][str(s.A / "examples" / k / tail)]

        verify_calls(item["verdict"])
        results[k] = dict(
            mask=region["mask"] == previous("mask.png")
            and (region["area"], region["box"]) == (info["area"], info["box"]),
            tiles=region["tiles"] == [tile["fingerprint"] for tile in info["tiles"]],
            answer=answer["packet"] == previous("answer.eqg")
            and answer["raw"] == old["raw"]
            and answer["text"] == old["text"]
            and answer["stop"] == old["stop"]
            and answer["hash"] == old["visible"],
            compared=len(item["verdict"]["calls"]) == 6,
        )
    first = next(
        (n for n, r in enumerate(observed["rows"], 1) if r["region"]["tiles"]), None
    )
    selected = observed["selected"]
    assert (selected["row"] if selected else None) == first
    if first == 1:
        again = selected["area"]
        results["again"] = dict(
            answer=again["answer"]["packet"]
            == base["files"][str(s.A / "examples/again/answer.eqg")],
            mask=again["mask"] == base["files"][str(s.A / "examples/again/mask.png")],
        )
    return results


def main(pin, recount, plan, list_sha):
    entry = c.start()
    if OUT.exists() or FILES.exists():
        raise FileExistsError("Results exist")
    product = s.read("product", pin)
    c.verify(product["files"])
    c.check(VOTES, recount)
    protocol = c.check(PLAN, plan).read_text()
    c.check(SMALL, list_sha)
    assert BEFORE in protocol and AFTER in protocol
    bindings = c.pins(
        [
            VOTES,
            SMALL,
            PLAN,
            s.path("product"),
            s.R / "inspection.py",
            DRIVER,
            "research/sightline/checkout.py",
            "research/follow_ink/machine.py",
            "research/visual_dialogue/common.py",
            s.R / "study.py",
        ]
    )
    prompt = dict(questions=product["questions"], plain=BEFORE, again=AFTER)
    SCRATCH.mkdir(parents=True, mode=0o700, exist_ok=True)
    with TemporaryDirectory(dir=SCRATCH) as t:
        private = Path(t).resolve()
        root = private / "package"
        install = checkout(root)
        trace = private / "results"
        trace.mkdir(mode=0o700)
        c.save(trace / "prompts.json", prompt)
        os.link(DRIVER, root / "visit.py")
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        for k in ("PYTHONPATH", "EQUISYMBOL_ILM_ROOT"):
            env.pop(k, None)
        first = machine.sample(0)
        # Follow the published setup. The text alphabet lives in the verified
        # snapshot and must be linked inside this new checkout before first use.
        setup = install_module(root, "equisymbol.setup_sightline")
        if setup["result"]["alphabet"] != "linked":
            raise ValueError("The isolated package did not install its tokenizer")
        install["setup"] = setup
        subprocess.run(
            [sys.executable, "-u", "visit.py", str(trace)],
            env=env,
            cwd=root,
            check=True,
            timeout=2350,
        )
        end = machine.sample(0)
        record = c.read(trace / "output.json")
        comparison = parity(product, record)
        published = {}
        for path in sorted(trace.iterdir()):
            if path.suffix not in (".eqg", ".png"):
                continue
            dest = FILES / path.name
            published[str(dest)] = c.install(dest, lambda f: f.write(path.read_bytes()))
            dest.chmod(0o644)
    c.verify(bindings)
    c.verify(install["files"])
    c.verify(published)
    totals = c.cost(entry)
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    totals.update(
        child_cpu_s=child.ru_utime + child.ru_stime,
        board=[first, end],
        whole_board_j=machine.consumed(first, end),
    )
    ok = (
        all(all(r.values()) for r in comparison.values())
        and record["isolated"]
        and bool(record["answer_as_source"])
        and record["port_closed"]
    )
    receipt = dict(
        stage="inspection",
        bindings=bindings,
        installation=install,
        product=pin,
        recount=recount,
        prompts=prompt,
        measurements=record,
        parity=comparison,
        matched=ok,
        files=published,
        cost=totals,
    )
    sha = c.save(OUT, receipt)
    OUT.chmod(0o644)
    print("inspection", sha, ok, round(totals["wall_s"], 3), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
