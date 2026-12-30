"""Observe a private CPU installation with no imports from the checkout."""

import json
import os
from pathlib import Path
from platform import python_version, system, machine
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from research.visual_dialogue import common as c

PROTOCOL = "e61edc6255c57e30aa5a54da3a5936c32355e19ed2cf6262e47151cdcf08d000"
A = c.BASE / "print-station"
R = Path("research/print_station")
W = c.HOME / "print-station"
ITEMS = "4b18eec410491af15b63b5c84bf38af3a8328eceae7d1071465bff54f0b324a9"
APP = c.BASE / "passage-application"


def boxed(root, *args, blocked=None):
    # Separate processes do not share a model, a user profile or a working directory.
    with TemporaryDirectory(dir=W) as prefix:
        tmp = Path(prefix).resolve()
        home = tmp / "empty"
        home.mkdir()
        env = dict(
            PATH=os.environ["PATH"],
            HOME=str(home),
            LANG="C.UTF-8",
            HF_HOME=str(home / "hub"),
            XDG_CACHE_HOME=str(home / "cache"),
            CUDA_VISIBLE_DEVICES="-1",
            OMP_NUM_THREADS="1",
            PYTHONNOUSERSITE="1",
        )
        tick = perf_counter()
        p = subprocess.run(
            [sys.executable, "-IB", str(root / "station.py"), *args],
            check=False,
            capture_output=True,
            cwd=tmp,
            env=env,
            timeout=420,
        )
        elapsed = perf_counter() - tick
        if blocked:
            assert p.returncode and not p.stdout and blocked in p.stderr
            return elapsed
        assert p.returncode == 0, p.stderr.decode(errors="replace")[-980:]
        data = [json.loads(x) for x in p.stdout.decode().splitlines()]
        cli = None
        if args[0] == "ask":
            current = tmp / "found"
            log = json.loads((current / "read.json").read_bytes())
            assert (current / "index.html").stat().st_size > 0
            assert len(log["turns"]) == len(data) == 2
            cli = []
            for i, record in enumerate(log["turns"], 1):
                out = current / f"{i:03d}"
                for k in ("answer", "source", "question"):
                    assert record[k]["packet"] == c.sha(out / (k + ".eqg"))
                    assert record[k]["png"] == c.sha(out / (k + ".png"))
                assert data[i - 1]["text"] == record["answer"]["text"]
                cli.append(
                    dict(
                        reader=record["reader"],
                        page=record["page"],
                        query=record["question"]["packet"],
                        answer=record["answer"]["packet"],
                        original=record["source"]["packet"],
                        hypothesis=(record["view"] or log["page"])["packet"],
                        stop=record["action"],
                        number=record["number"],
                        answer_picture=record["answer"]["png"],
                        original_picture=record["source"]["png"],
                        text=record["answer"]["text"],
                        box=(record["evidence"] or {}).get("boxes"),
                        history=record["previous"],
                        confidence=record["probability"],
                    )
                )
        return data, elapsed, cli


def cli_case(path, examples, records):
    key = examples[0]["key"]
    folder = (APP / "cards" / key).resolve()
    calls = [
        t["reading"] for t in records if t["key"] == key and t["method"] == "picture"
    ]
    _, seconds, got = boxed(
        path,
        "ask",
        "--page",
        folder / "page.png",
        "--read",
        folder / "q1.png",
        "--read",
        folder / "q2.png",
        "--out",
        "found",
    )
    assert got == calls
    return dict(example=key, answers=len(calls), seconds=seconds)


def probe(path, doc):
    # Quarantine only the newly created link. Never write to an asset.
    key = next(k for k in doc["files"] if k.endswith("lines.safetensors"))
    target = path / key
    original = path / "inventory.json"
    k = c.sha(original)
    with TemporaryDirectory(dir=W) as temp:
        safe = Path(temp)
        target.rename(safe / "camera")
        try:
            missing = boxed(path, "check", blocked=b"Missing station asset")
        finally:
            (safe / "camera").rename(target)
        index = json.loads(original.read_bytes())
        index["files"][key]["sha256"] = "f" * 64
        original.rename(safe / "index")
        try:
            original.write_text(json.dumps(index))
            changed = boxed(path, "check", blocked=b"Unexpected or changed file")
        finally:
            (safe / "index").replace(original)
        assert c.sha(original) == k
    values, wall, _ = boxed(path, "check")
    assert len(values) == 1 and values[0]["index"] == k
    return dict(loaded=values[0], check_s=wall, missing_s=missing, changed_s=changed)


def main(verify_pin, cpu_pin):
    t = c.start()
    os.umask(0o077)
    assert int(c.cost(t)["memory.max"]) <= 10 << 30
    from equisymbol import print_station as kit
    from equisymbol.direct_release import MODELS

    accepted = c.BASE / "direct-reader/cited-verify.json"
    spec = c.read(accepted, verify_pin)
    assert spec["verified"] and spec["qualified"] and MODELS["cited"] == spec["index"]
    cpu = c.read(APP / "cpu.json", cpu_pin)
    assert cpu["device"] == "cpu" and len(cpu["entries"]) == 48
    items = c.read(APP / "questions.json", ITEMS)
    b = c.pins(
        [
            R / "install.py",
            "equisymbol/print_station.py",
            "tools/station.py",
            "equisymbol/direct_release.py",
            c.check(A / "protocol.md", PROTOCOL),
            accepted,
            APP / "cpu.json",
            APP / "questions.json",
            *cpu["inputs"],
        ]
    )
    target = W / "current"
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert (
        not target.exists()
        and not target.is_symlink()
        and not (A / "installation.json").exists()
    )
    with TemporaryDirectory(dir=W) as partial:
        stage = Path(partial) / "station"
        started = perf_counter()
        installed = kit.install(stage)
        setup = perf_counter() - started
        doc = c.read(stage / "inventory.json", installed["inventory"])
        assert doc["count"] == installed["files"]
        hard = 0
        names = doc["files"]
        assert all(
            k.endswith(".json") and k.count("/") == 3
            for k in names
            if k.startswith("evidence/")
        )
        assert len([k for k in names if k.startswith("evidence/")]) == 6
        for name, d in names.items():
            path = stage / name
            assert not path.is_symlink() and path.resolve() == path.absolute()
            assert path.is_file() and c.sha(path) == d["sha256"]
            if d["kind"] == "asset":
                assert path.samefile(d["src"])
                hard += 1
            if d["kind"] == "program":
                assert name.endswith((".py", ".js", ".html", ".css", ".cpp"))
        assert not any(
            (stage / item).exists()
            for item in (".git", "data", "tests", "datasets", "paper")
        )
        assert not any(".local/multimodal" in k for k in names)
        check = probe(stage.resolve(), doc)
        assert check["loaded"]["about"]["release"] == cpu["reader"]
        stage.rename(target)
    cli = cli_case(target.resolve(), items, cpu["entries"])
    c.verify(b)
    ix = installed["inventory"]
    assert c.sha(target / "inventory.json") == ix
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0" and cost["wall_s"] < 3600
    key = c.save(
        A / "installation.json",
        dict(
            stage="installation",
            bindings=b,
            source=cpu_pin,
            inventory=ix,
            entries=installed["files"],
            sizes=installed["size"],
            links=hard,
            direct=spec["index"],
            checks=check,
            cli=cli,
            cost=cost,
            setup_s=setup,
            python=python_version(),
            system=system(),
            machine=machine(),
            verified=True,
            compiler=subprocess.check_output(
                ["g++", "-dumpfullversion"], text=True
            ).strip(),
        ),
    )
    print("installation", key, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
