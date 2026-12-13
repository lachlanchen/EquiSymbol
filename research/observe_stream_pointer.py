"""Measure source images only. The downstream learner alone reads the supervised spans."""

from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from radial import stream_pointer_vision as sight
from radial.stream_folio import Folio
from radial.stream_optical_words import OpticalReader, PUBLIC

from research import prepare_stream_pointer as data
from research.observe_stream_crop_learning import numerical
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy
from research.stream_legend import sha, read, write

HERE = "research/observe_stream_pointer.py"
METHOD = data.OUT / "estimator.md"
PROTOCOL = "cda64492a4ae89d7187d549085a870fdb1c77d6e393146bc1815d7e790e1500a"
OPTICAL = "da9bf0b51f2557ea292a766410b8b89a0c1e1efbc8811932072ee6b6a23c3d83"
SENSOR = data.OUT / "observation.json"
DIR = data.HERE / "sight"
FILES = ("bank.npy", "reading", "names")
GROUP = 512


def limits(begin, run):
    cost = resources(begin)
    assert cost["allocated"] < 21 * 2**30 and cost["cgroup_peak"] <= 20 * 2**30
    assert (
        cost["wall_seconds"] < 14400 and cost["swap"] == 0 and run.world == 1 and "4090" in cost["name"]
    )
    return cost


def signatures(material):
    if sha(METHOD) != PROTOCOL or sha(PUBLIC / "choice.json") != OPTICAL:
        raise ValueError("Changed registration or observed layer")
    data.signed(material)
    return {
        str(p): sha(p)
        for p in [
            HERE,
            METHOD,
            PUBLIC / "choice.json",
            "research/observe_stream_crop_learning.py",
            "research/stream_foreign_features.py",
            "research/stream_runtime.py",
            "research/train_stream_corpus.py",
            "radial/stream_pointer_vision.py",
            "radial/stream_optical_words.py",
            "radial/stream_reading_layer.py",
            "radial/stream_typebank.py",
            "radial/stream_reading_pixels.py",
        ]
    }


def validate(record):
    if not record or sha(SENSOR) != record:
        raise ValueError("Missing optical record")
    a = read(SENSOR)
    assert a["bindings"] == signatures(a["material"])
    assert set(a["files"]) == set(FILES) and all(sha(DIR / k) == v for k, v in a["files"].items())
    return a


def load(root=DIR):
    bank = np.load(root / "bank.npy", allow_pickle=False)
    readings = np.memmap(root / "reading", sight.INDEX, "r")
    names = (root / "names").read_bytes().decode()
    assert len(set(names)) == len(names) == 34840
    return bank, readings, names


def present(images, group):
    sections = np.column_stack([group["question"], group["page"]]).reshape(-1).astype(int).tolist()
    x = int(group["keys"][0])
    return np.array(images[x : x + sum(sections)]), sections


@torch.inference_mode()
def inspect(reader, bank, tiles, keys, sizes):
    forms = []
    measurements = []
    i = 0
    for k in sizes:
        section = keys[i : i + k]
        forms.append(Folio(tuple(tiles[v - 1] for v in section)))
        measurements.append(bank[torch.as_tensor(section.astype(int))].cpu())
        i += k
    assert i == len(keys)
    replay = reader.project(forms, measurements, max_positions=3072)
    reading = sight.estimate(reader, bank, keys, sizes)
    assert "".join(s.letters for s in replay) == sight.spell(reader.alphabet, reading)
    for col, part in (("confidence", "probability"), ("second", "rival")):
        raw = np.concatenate([np.asarray(getattr(r, part), np.float16) for r in replay])
        assert np.array_equal(raw, reading[col])
    return dict(
        shapes=len(keys),
        fields=len(forms),
        questions=len(forms) // 2,
        shot=sha_bytes(b"".join(bytes.fromhex(s.fingerprint) for s in forms)),
        code_sha256=sha_bytes(b"".join(r.data for r in replay)),
    )


def sha_bytes(data):
    from hashlib import sha256

    return sha256(data).hexdigest()


@torch.inference_mode()
def main(material):
    begin = perf_counter()
    numerical()
    torch.set_num_threads(1)
    if SENSOR.exists() or DIR.exists():
        raise ValueError("Retain the measured visuals")
    bind = signatures(material)
    idx, images = data.rows()
    tiles = list(data.images())
    with job(0.78) as run, TemporaryDirectory(dir=data.HERE) as tmp:
        start = energy(run.gpus)
        dest = Path(tmp)
        reader = OpticalReader.load(OPTICAL, device=run.device)
        table = sight.ink_bank(reader, tiles)
        np.save(dest / "bank.npy", table.half().numpy(), allow_pickle=False)
        (dest / "names").write_bytes(reader.alphabet.encode())
        bank = table.to(device=run.device)
        check = {}
        for t in [0, 1]:
            group = idx[np.flatnonzero(idx["task"] == t)[:8]]
            check[t] = inspect(reader, bank, tiles, *present(images, group))
        count = 0
        high = 0
        t0 = perf_counter()
        with (dest / "reading").open("wb") as f:
            for base in range(0, len(idx), GROUP):
                group = idx[base : base + GROUP]
                assert count == int(group[0]["keys"])
                values, lengths = present(images, group)
                raw = sight.estimate(reader, bank, values, lengths)
                count += len(raw)
                high += int((raw["confidence"] >= 0.95).sum())
                f.write(raw.tobytes())
                if not base % (GROUP * 8):
                    print(base + len(group), count, high, round(perf_counter() - t0, 2), flush=True)
        assert count == len(images)
        table2, records, letters = load(dest)
        assert (
            letters == reader.alphabet
            and len(records) == len(images)
            and np.array_equal(table2, table.numpy())
        )
        rec = dict(
            bindings=bind,
            protocol=PROTOCOL,
            material=material,
            optical=OPTICAL,
            selected=reader.label,
            observations=count,
            above_095=high,
            requests=len(idx),
            unique=len(tiles),
            profiles=check,
            files={k: sha(dest / k) for k in FILES},
            projection_seconds=perf_counter() - t0,
            energy_before=start,
            energy_after=energy(run.gpus),
            cost=limits(begin, run),
        )
        dest.rename(DIR)
    write(SENSOR, rec)
    print(sha(SENSOR), rec["cost"], count, high, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
