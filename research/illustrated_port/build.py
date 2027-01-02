"""Build a checked overlay with only the additional serving code and parameters."""

import json
from pathlib import Path
import os
import sys

from tools import illustrated_port as ext, reader_edition as reader
from research.visual_dialogue import common as c

TRIAL = c.BASE / "glyph-studio"
E = c.BASE / "illustrated-port"
WORK = c.HOME / "illustrated-port"
KIT = WORK / "edition"
K = Path("research/illustrated_port")
OLD = "62f2b06d72db87e4ccba6ccfbec1d0752deeab48df549f99a04befe4cd42a6e8"
PROTOCOL = "8db32a396945d0c5b6211810bdd5efa28e3bb251d3b8fa8df10888fbdccbb7f2"


def extras(release):
    body = Path("equisymbol")
    bank = Path("models/glyph-stream/ink-in-context")
    names = [
        Path("tools/illustrated_port.py"),
        Path("tools/ilm-glyph-studio"),
        body / "visual_dialogue/ink_slots.py",
        bank / "detector.json",
        bank / "lines.safetensors",
    ]
    for folder in ("marked_paragraphs", "reading_spaces", "glyph_studio"):
        for name in sorted((body / folder).iterdir()):
            if name.is_file() and name.suffix in {".py", ".js"}:
                names.append(name)
    private = Path(".local/stream-v1")
    pins = release["installed"]
    simple = {
        private / "reading-spaces/gaps.safetensors": pins["spaces"][0],
        private / "marked-paragraphs/pair.npz": pins["positions"],
    }
    for mode, pin in pins["writing"].items():
        assert mode in ("number", "work")
        simple[private / "written-numbers" / (mode + ".safetensors")] = pin
    assert len(simple) == 4
    for file, pin in simple.items():
        assert c.sha(file) == pin
    out = {str(x): ext.base.identify(x) for x in [*names, *simple]}
    assert len(out) == len(names) + len(simple)
    for k, v in out.items():
        if k in release["bindings"]:
            assert v[1] == release["bindings"][k]
    return out


def closure(key):
    rec = ext.verify(KIT, external=False, expected=key)
    links, parts, clean_key = reader.plan(ext.ROOT)
    assert key == clean_key
    info, _ = ext.base.manifest(KIT)
    patch, _ = ext.inventory(KIT)
    names = [*info["files"], *patch["files"], str(ext.MANIFEST), str(ext.base.MANIFEST)]
    assert sorted(names) == sorted(
        str(f.relative_to(KIT)) for f in KIT.rglob("*") if f.is_file()
    )
    assert set(names) == links | parts.keys()
    assert all((KIT / f).samefile(Path(f)) for f in links)
    assert all((KIT / f).read_bytes() == v for f, v in parts.items())
    assert not any(k.startswith(("data/", "evidence/", "tests/")) for k in names)
    assert sum((KIT / k).stat().st_size for k in names) == rec["bytes"]
    files = patch["files"]
    return dict(
        installed=rec,
        extra=sum(r[0] for r in files.values()),
        parameters=sum(
            v[0] for k, v in files.items() if k.endswith((".safetensors", ".npz"))
        ),
        base=sum(z[0] for z in info["base"].values()),
        fonts=sum(z[0] for z in info["fonts"].values()),
        extension_files=len(files),
        hardlinks=len(links),
        projected=len(parts),
    )


def replay_gate(release):
    """Validate both schedules explicitly and retain the comparison across them."""
    if not release["verified"] or not release["schedule_replay"]:
        raise ValueError("A within-schedule replay is missing")
    arms = release["private"]
    if release["replay"] != all(p["pass_all"] for p in arms.values()):
        raise ValueError("Wrong cross-schedule comparison")
    views = [
        (arms["spaces"]["shape"], 12),
        (arms["figures"]["shape"], 16),
        *((arms["numbers"]["shape"][v], 12) for v in ("number", "work")),
    ]
    for stats, n in views:
        if not (
            stats["archive"] == stats["single"] == stats["calls"] == n
            and stats.get("changed_path", 0) + stats.get("identical_path", 0) == n
            and 0 <= stats["same_across_shapes"] <= n
        ):
            raise ValueError("Incomplete verification under corresponding batch shape")
    a = arms["spaces"]["counts"]
    if a["picture_same"] != 12 or a["question_same"] != 12:
        raise ValueError("Changed letters")
    if set(arms["numbers"]["counts"]) != {"number", "work"} or set(
        arms["figures"]["counts"]
    ) != {"two", "four"}:
        raise ValueError("Missing replay conditions")
    if any(p["input_same"] != 12 for p in arms["numbers"]["counts"].values()):
        raise ValueError("Changed calculation")
    if any(
        p["picture_same"] != 8 or p["question_same"] != 8 or p["plain_checked"] != 2
        for p in arms["figures"]["counts"].values()
    ):
        raise ValueError("Changed illustration")
    return dict(
        scheduled=sum(n for _, n in views),
        same_across_shapes=sum(p["same_across_shapes"] for p, n in views),
        same_shape=True,
        cross_shape=release["replay"],
    )


def main(pin):
    os.umask(0o077)
    t = c.start()
    assert not (E / "build.json").exists() and not KIT.exists()
    current = c.read(TRIAL / "trial.json", pin)
    comparison = replay_gate(current)
    c.verify(current["bindings"])
    old = ext.base.verify(external=False, expected=OLD)
    b = c.pins(
        [
            c.check(E / "protocol.md", PROTOCOL),
            TRIAL / "trial.json",
            c.check(
                TRIAL / "reopening.md",
                "c82c55bad2ce76d1116c41ee4b66b0d1c7a112868b2daced23c596c3fa93e7d1",
            ),
            K / "build.py",
            "tools/reader_edition.py",
            "tests/test_reader_edition.py",
            E / "packing.md",
            ext.base.MANIFEST,
            "tools/illustrated_port.py",
            "tests/test_illustrated_port.py",
        ]
    )
    folder = ext.MANIFEST.parent
    folder.mkdir(parents=True, exist_ok=True)
    files = extras(current)
    data = dict(format=ext.VERSION, previous=old["sha256"], trial=pin, files=files)
    raw = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()
    if not ext.MANIFEST.exists():
        c.install(ext.MANIFEST, lambda f: f.write(raw))
    assert ext.MANIFEST.read_bytes() == raw and c.sha(ext.MANIFEST) == reader.SUPPLIED
    WORK.mkdir(parents=True, exist_ok=True)
    key = reader.create(KIT)["sha256"]
    inventory = closure(key)
    print(inventory, flush=True)
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    record = c.save(
        E / "build.json",
        dict(
            verified=True,
            stage="build",
            bindings=b,
            trial=pin,
            comparison=comparison,
            manifest=key,
            supplied=reader.SUPPLIED,
            inventory=inventory,
            cost=cost,
        ),
    )
    print("build", record, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
