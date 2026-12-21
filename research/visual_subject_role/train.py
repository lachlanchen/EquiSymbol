"""Four images per teaching set. No optical alphabet or held request enters the network."""

import random
from pathlib import Path
from collections import Counter
import sys
from tempfile import TemporaryDirectory
import numpy as np
from equisymbol.visual_dialogue import ink, spot_ink
from research.visible_subject import sources
from . import lessons, paper, source, study as s
from .study import c, old

DATA = s.W / "train"
FIELDS = "input.npz"
ROWS = "groups.jsonl.gz"


def make_set(rng, lang, two, alphabet, excluded, occupied, rejected=None):
    for _ in range(128):
        patterns = lessons.lesson(lang, two, rng)
        if any(c.identity(t) in excluded for t in patterns):
            continue
        if not all(ink.supported(t) for t in patterns):
            continue
        names = rng.sample(alphabet, 2 if two else 4)
        face = bool(rng.randrange(2))
        damage = rng.randrange(32) if rng.randrange(4) else 0
        shapes = [ink.letter(x, face) for x in names]
        if len({(g.width, g.height) for g in shapes}) != 1 or len(
            {g.rgba for g in shapes}
        ) != len(names):
            continue
        if any(t in pat for pat in patterns for t in names):
            continue
        if two:
            views = [
                (pat, tuple(names[::step]), req)
                for req, pat in enumerate(patterns)
                for step in (1, -1)
            ]
        else:
            views = [(patterns[0], (name,), 0) for name in names]
        labels = []
        ims = []
        for frame, chars, req in views:
            line, at = paper.fill(frame, chars)
            if c.identity(line) in excluded:
                break
            try:
                image, xy = paper.render(line, (at[req],), face, damage)
            except ValueError:
                break
            labels.append(
                dict(
                    question=line,
                    word=chars[req],
                    index=at[req],
                    centre=xy[0],
                    rgb=ink.visual_hash(image),
                    size=image.size,
                )
            )
            ims.append(image)
        if len(labels) != 4:
            continue
        hashes = {q["rgb"] for q in labels}
        if len(hashes) != 4 or occupied.intersection(hashes):
            continue
        pairs = ((0, 1), (2, 3)) if two else ((0, 1), (0, 2), (0, 3))
        assert all(labels[first]["size"] == labels[k]["size"] for first, k in pairs)
        # Changing adjacent ink can change the measured contrast moment
        # after interpolation and JPEG. Reject all four if any pair moves.
        if any(labels[first]["centre"] != labels[k]["centre"] for first, k in pairs):
            if rejected is not None:
                rejected["damaged" if damage else "plain"] += 1
                delta = max(
                    abs(a - b)
                    for first, k in pairs
                    for a, b in zip(
                        labels[first]["centre"], labels[k]["centre"], strict=True
                    )
                )
                rejected["max_coordinate_drift_px"] = max(
                    delta, rejected["max_coordinate_drift_px"]
                )
            continue
        occupied.update(hashes)
        return dict(
            two=two,
            lang=lang,
            frames=patterns,
            subjects=names,
            serif=face,
            damage=damage,
            labels=labels,
        ), ims
    raise RuntimeError("Could not construct distinct teaching prints")


def freeze(folder, block, sets=s.SETS):
    rng = random.Random(s.SEED)
    bag = set(block["names"])
    alphabet = [v for v in sources.basic() if v not in bag]
    excluded = set(block["templates"]) | set(block["questions"])
    occupied = set(block["rgb"])
    zero = len(occupied)
    labels = []
    offsets = [0]
    targets = []
    sizes = []
    kinds = Counter()
    rejected = Counter()
    casefolded = set()
    ordinary = set()
    names = set()
    fs = folder / "pixels.u8"
    with fs.open("xb") as fd:
        for i in range(sets):
            lang = "zh" if i % 2 else "en"
            two = bool(i % 4 >= 2)
            packet, images = make_set(
                rng, lang, two, alphabet, excluded, occupied, rejected
            )
            labels.append(packet)
            ordinary.update(set("".join(packet["frames"])) & bag)
            names.update(packet["subjects"])
            kinds[lang + ("_pair" if two else "_single")] += 1
            for im, r in zip(images, packet["labels"], strict=True):
                b = spot_ink.sample(im).tobytes()
                fd.write(b)
                offsets.append(offsets[-1] + len(b))
                targets.append(r["centre"])
                sizes.append(im.size)
                casefolded.add(c.identity(r["question"]))
            if i % 512 == 511:
                print("sets", i + 1, flush=True)
    assert len(targets) == sets * 4 == len(occupied) - zero
    assert names.isdisjoint(bag) and casefolded.isdisjoint(excluded)
    frames = np.memmap(fs, dtype="uint8", mode="r")
    assert offsets[-1] == len(frames)
    with (folder / FIELDS).open("xb") as fd:
        np.savez(
            fd,
            wh=np.array(sizes, dtype=np.int32),
            centres=np.asarray(targets, np.float32),
            raw=frames,
            offsets=np.array(offsets, dtype=np.int64),
        )
    del frames
    fs.unlink()
    return dict(
        sets=sets,
        images=4 * sets,
        kinds=dict(kinds),
        centre_rejections=dict(rejected),
        subjects=len(names),
        blocked=len(bag),
        blocked_seen_in_context=len(ordinary),
        questions=len(casefolded),
        pixels=offsets[-1],
        bytes=(folder / FIELDS).stat().st_size,
        overlap=dict(subjects=0, questions=0, images=0, templates=0),
        files={FIELDS: c.sha(folder / FIELDS), ROWS: c.rows(folder / ROWS, labels)},
    )


def main(pin):
    t = s.begin("train")
    a, b = s.read("source", pin)
    b.update(
        s.bind(
            Path(__file__).relative_to(Path.cwd()),
            s.R / "lessons.py",
            old.R / "sources.py",
            old.R / "sentence_frames.py",
            old.R / "frames.py",
        )
    )
    excluded = c.read(source.FRAMES / "exclude.json", a["files"]["exclude.json"])
    if DATA.exists():
        raise FileExistsError(DATA)
    with TemporaryDirectory(dir=s.W) as td:
        meta = freeze(Path(td), excluded)
        assert len(meta["kinds"]) == 4 and set(meta["kinds"].values()) == {s.SETS // 4}
        Path(td).rename(DATA)
    s.publish("train", t, b, source=pin, seed=s.SEED, **meta)


if __name__ == "__main__":
    main(*sys.argv[1:])
