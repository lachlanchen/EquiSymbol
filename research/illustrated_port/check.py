"""Inspect the packet signatures only after isolated generation has finished."""

from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from research.studio_port import clean
from research.studio_ink import study
from .build import c, E, ext, closure, TRIAL, KIT, WORK, K


def inputs(directory, doc):
    from research.studio_ink import cases
    from research.glyph_studio import examples

    samples = []
    text = dict(
        paragraph=cases.NOTICE[0][0], question=cases.NOTICE[0][1], art={}, compute={}
    )
    for lang in ("en", "zh"):
        for i in (0, 1):
            k = f"{lang}-{i}.png"
            samples.append(c.check(TRIAL / "trial" / k, doc["assets"][k]))
        text["art"][lang] = examples.MESSAGES[lang][1]
        text["compute"][lang] = examples.CALCULATIONS[lang][0]

    def add(name, raw):
        path = directory / name
        path.write_bytes(raw)
        samples.append(path)

    add("source.eqr", study.prior(study.WRITE, "desktop-source.eqr"))
    from radial.stream_folio import png

    for i, picture in enumerate(examples.latin()):
        add(f"vi-{i}.png", png(picture))
    add("inputs.json", json.dumps(text, ensure_ascii=False).encode())
    assert len(samples) == 8
    return samples


def compare(records, doc):
    calls = records["calls"]
    prior = doc["previous"]
    counts = {}

    def match(key, field, expected):
        value = calls[key][field]
        actual = value["sha"] if value else None
        if actual != expected:
            raise ValueError(f"Mismatch for {key}, field {field}")
        counts[field] = counts.get(field, 0) + 1

    for k in ("first", "last"):
        for name in ("answer", "source", "question", "citation"):
            match(k, name, prior["notice0"][name]["sha"])
    for name in ("source", "answer"):
        match("translate", name, prior["translation"][name]["sha"])
    match("again", "source", prior["translation"]["answer"]["sha"])
    assert records["spacing"] == doc["web"]["displays"]["desktop"]["spacing"]
    assert doc["web"]["displays"]["phone"]["spacing"] == records["spacing"]
    for unit in doc["authored"]["answers"]:
        stamp = f'{unit["language"]}-{unit["order"]}'
        key = stamp + "-" + str(unit["target"])
        match(stamp, "source", unit["source"])
        match(key, "answer", unit["answer"])
        match(key, "citation", unit["answer"])
        match(key, "source", unit["source"])
        row = calls[key]
        assert row["bounds"] == [unit["index"], unit["index"] + 1]
        assert row["index"] == unit["index"] and row["candidates"] == unit["locations"]
        assert row["stop"] == "single_selection"
        if unit["order"] == unit["target"] == 0:
            match(key + "-reopen", "source", unit["answer"])
    for unit in doc["calculation"]:
        key = unit["mode"] + "-" + unit["lang"]
        match(key, "answer", unit["reply"])
        assert calls[key]["stop"] == unit["stop"]
        if unit["reply"]:
            match(key + "-reopen", "source", unit["reply"])
    assert len(calls) == (2 + 12 + 2 + 4 + 1 + 2) + sum(
        bool(m["reply"]) for m in doc["calculation"]
    )
    return counts


PROGRAM = [
    "-c",
    "import sys;sys.path.insert(0,'/model');from equisymbol.glyph_studio.__main__ import main;sys.exit(main())",
]


def cli(samples, work, service):
    result = {}
    for label, args, want in (
        (
            "ask",
            [
                "--file",
                "/sample/0",
                "--find",
                "latin",
                "--question",
                json.loads(samples[7].read_bytes())["art"]["en"][0],
            ],
            "en-0-0",
        ),
        ("read", ["--file", "/output/ask/answer/reading.eqr", "--mode", "read"], None),
    ):
        t = perf_counter()
        argv = (
            clean.isolated(KIT, work, gpu=bool(want), wrappers=samples[:1])
            + PROGRAM
            + args
            + ["--out", label]
        )
        done = subprocess.run(argv, capture_output=True, text=True, timeout=380)
        if done.returncode:
            print(done.stderr[-1200:], flush=True)
            raise RuntimeError("CLI failed: " + label)
        report = json.loads(done.stdout)
        target = work / label
        assert c.read(target / "trace.json") == report["trace"]
        if want:
            ref = service["calls"][want]
            assert ref["bounds"] == report["trace"]["bounds"]
            group = dict(
                input="source",
                answer="answer",
                question="question",
                citation="citation",
            )
        else:
            ref = service["calls"]["en-0-0-reopen"]
            group = dict(input="source")
        fields = {}
        from PIL import Image

        for sub, name in group.items():
            root = target / sub
            digest = c.sha(root / "reading.eqr")
            assert digest == ref[name]["sha"]
            graphics = {}
            for stem in ("original", "reading"):
                buf = (root / (stem + ".png")).read_bytes()
                with Image.open(BytesIO(buf)) as im:
                    im.verify()
                graphics[stem] = c.digest(buf)
            fields[sub] = dict(stream=digest, png=graphics)
        result[label] = dict(seconds=perf_counter() - t, fields=fields)
    return result


def main(pin):
    t = c.start()
    os.umask(0o077)
    assert not (E / "check.json").exists() and os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    release = c.read(E / "build.json", pin)
    assert release["verified"]
    c.verify(release["bindings"])
    key = release["manifest"]
    assert release["inventory"] == closure(key)
    boot = ext.verify(KIT, expected=key)
    trial = c.read(TRIAL / "trial.json", release["trial"])
    b = c.pins(
        [
            E / "build.json",
            TRIAL / "trial.json",
            K / "exercise.py",
            E / "repacking.md",
            K / "check.py",
            K / "build.py",
            ext.MANIFEST,
            "research/studio_port/clean.py",
            "research/glyph_studio/examples.py",
            "research/studio_ink/cases.py",
            "research/studio_ink/study.py",
            "tools/illustrated_port.py",
        ]
    )
    # Bubblewrap needs a pre-existing mount point inside the read-only model.
    # This empty directory holds no inputs. The lock itself lives on tmpfs.
    mount = KIT / ".local/multimodal"
    if not mount.exists():
        mount.mkdir(mode=0o700)
    if mount.is_symlink() or not mount.is_dir() or any(mount.iterdir()):
        raise ValueError("Expected an empty mount point")
    with TemporaryDirectory(dir=WORK) as d:
        folder = Path(d)
        samples = inputs(folder, trial)
        out = folder / "out"
        out.mkdir()
        assert not list(out.iterdir())
        signatures = [c.sha(k) for k in samples]
        print("Complete portable installation", boot, flush=True)
        start = perf_counter()
        result = json.loads(
            clean.run(
                ["/trial.py"],
                out,
                root=KIT,
                timeout=600,
                gpu=True,
                program=K / "exercise.py",
                wrappers=samples,
            )
        )
        seconds = perf_counter() - start
        print("Isolated", len(result["calls"]), seconds, flush=True)
        fields = compare(result, trial)
        print("Comparisons", fields, flush=True)
        terminal = cli(samples, out, result)
        assert signatures == [c.sha(k) for k in samples]
    assert release["inventory"] == closure(key)
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0" and cost["wall_s"] < 1800
    digest = c.save(
        E / "check.json",
        dict(
            verified=True,
            stage="check",
            manifest=key,
            bindings=b,
            trial=release["trial"],
            build=pin,
            installed=boot,
            samples=signatures,
            fields=fields,
            process_s=seconds,
            service=result,
            terminal=terminal,
            cost=cost,
        ),
    )
    print("check", digest, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
