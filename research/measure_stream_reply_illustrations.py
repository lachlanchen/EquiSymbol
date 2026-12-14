"""Project the protected training images into the input stream. No language weights."""

from collections import Counter
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory
import sys
import numpy as np
from PIL import Image
import torch
from safetensors.torch import save_file

from radial.stream_folio import Folio, Glyph
from radial.stream_reading_pixels import panel, coarse
from radial.stream_unlabelled_reader import camera, CAMERA, CAMERA_SHA
from radial.stream_typebank import embed
from radial.stream_intermediate import data_matrix
from radial.stream_optical_words import OpticalReader
from radial.stream_visual_slots import ASSETS, PIN
from research.stream_legend import sha, write
from research.emit_stream_inline import cpu, receipt
from research import stream_reply_illustrations as f
from research import stream_visual_dialogue as d
from research import stream_reply_spans as teacher


def rows(folder, reader, idx, old, source):
    teacher_only = teacher.Teacher(reader.freq)
    stats, frequencies = reader.pack(idx)
    prompt, answer = stats[:, 8], stats[:, 9]
    steps = stats[:, 0]
    assert np.all(stats[:, 1] + stats[:, 3] + 1 == answer)
    assert np.all(stats[:, 1] + stats[:, 2] + 1 == steps)
    assert np.all(stats[:, 7] == 1)
    assert int(prompt.sum()) == int(frequencies[0].sum()) + 4 * len(prompt)
    assert int(answer.sum()) == int(frequencies[1].sum()) + len(answer)
    assert frequencies[0, reader.targets].min() >= 1
    assert int(frequencies[0, reader.targets].sum()) == int(old["positions"].sum())
    assert int(frequencies[1, reader.targets].sum()) == sum(source["pictures"].values())
    rng = np.random.default_rng(8122912)
    groups = {}
    for j, (task, ct) in enumerate(source["tasks"].items()):
        ids = np.flatnonzero(old["task"] == j)
        assert len(ids) == ct
        sample = sorted(
            {
                ids[0],
                ids[-1],
                ids[old["positions"][ids].argmax()],
                *[ids[stats[ids, i].argmax()] for i in (0, 1, 2, 3, 6, 8, 9)],
                *rng.choice(ids, 48, replace=False),
            }
        )
        votes = Counter()
        for k in sample:
            a, b = reader.reference(idx[k])
            plan = teacher_only.independent(a, b)
            packed, actions = reader.pack(idx[k : k + 1], len(a), len(plan))
            assert len(plan) == steps[k] and a == packed[0].tolist() and actions[0].tolist() == plan
            assert int(reader.vis[a[2:-2]].sum()) == old["positions"][k]
            votes["response_drawings"] += int(reader.vis[b[:-1]].sum())
            votes["repeated_in_source"] += int(old["positions"][k] > old["distinct"][k])
        selected = stats[ids].sum(0)
        groups[task] = dict(
            n=ct,
            probes=len(sample),
            probe_details=dict(votes),
            source=int(selected[8]),
            target=int(selected[9]),
            lifts=int(selected[2]),
            lifted=int(selected[3]),
            drawn=int(selected[1]),
            steps=int(selected[0]),
            images_returned=source["pictures"].get(task, 0),
        )
    coverage = {}
    for s, t in (
        (384, 96),
        (768, 192),
        (1024, 256),
        (1536, 512),
        (2048, 768),
        (3072, 1024),
        (4096, 1536),
        (4096, 2048),
    ):
        ii = (prompt <= s) & (steps <= t)
        coverage[f"{s}x{t}"] = dict(
            pairs=int(ii.sum()),
            inputs=int(prompt[ii].sum()),
            targets=int(answer[ii].sum()),
            actions=int(steps[ii].sum()),
        )
    names = np.flatnonzero(frequencies.any(0) & (reader.vis == 0))
    assert int(stats.max()) < 65536
    np.save(folder / "lengths.npy", stats[:, [8, 9, 0]].astype("<u2"), allow_pickle=False)
    return names, dict(
        n=len(idx),
        source=int(prompt.sum()),
        targets=int(answer.sum()),
        steps=int(steps.sum()),
        source_images=int(frequencies[0, reader.targets].sum()),
        source_types=len(reader.targets),
        response_images=int(frequencies[1, reader.targets].sum()),
        distinct_response_images=int((frequencies[1, reader.targets] > 0).sum()),
        words=len(names),
        word_max=int(names.max()),
        repeated=int((old["positions"] > old["distinct"]).sum()),
        probes=sum(s["probes"] for s in groups.values()),
        groups=groups,
        coverage=coverage,
    )


@torch.inference_mode()
def camera_views(folder, keys, aliases):
    from types import SimpleNamespace
    from radial.stream_selection_base import lexicon
    from safetensors.numpy import load_file

    camera_net = camera()
    assert sha(CAMERA) == CAMERA_SHA
    ordinary, _ = teacher.alphabet()
    supplemental = load_file(teacher.HERE / "extra.safetensors")["keys"]
    news = np.setdiff1d(keys, np.r_[ordinary, supplemental])
    assert not np.intersect1d(np.r_[news, keys, ordinary, supplemental], aliases).size
    spelling = lexicon()[1].alphabet.spelling
    lens = SimpleNamespace(camera=camera_net)
    letters = torch.empty((len(news), 384), dtype=torch.float16)
    for j in range(0, len(news), 512):
        targets = news[j : j + 512]
        q = Folio(tuple(spelling.cell(chr(i)) for i in targets.tolist()))
        assert all(
            spelling.read(g.rgba) == chr(i).encode() for g, i in zip(q.cells, targets, strict=True)
        )
        (response,) = OpticalReader.observe(lens, [q.strip_labels()])
        letters[j : j + len(q)] = data_matrix(response, len(q))
    raw = np.load(f.HOME / "ink.npy", mmap_mode="r", allow_pickle=False)
    assert raw.dtype == np.uint8 and raw.shape == (len(aliases), 48, 48)
    out = torch.empty((len(raw), 384), dtype=torch.float16)
    observed = 0
    for j in range(0, len(raw), 512):
        images = 255 - raw[j : j + 512]
        pairs = np.stack([panel(q) for q in images])
        emb = embed(camera_net, pairs[:, 1].copy())
        blend = torch.from_numpy(coarse(pairs[:, 0])).flatten(1).float() / 255.0
        out[j : j + len(images)] = torch.cat((emb, blend), 1)
        if j % 8192 == 0 or len(images) < 512:
            print("edition", j + len(images), flush=True)
            sheet = Folio(tuple(Glyph.from_image(Image.fromarray(i)) for i in images))
            assert all(
                np.array_equal(g.pixels()[:, :, 0], im)
                for g, im in zip(sheet.cells, images, strict=True)
            )
            assert Folio.join([*sheet.pages(columns=16)]) == sheet.strip_labels()
            (repeat,) = OpticalReader.observe(lens, [sheet.strip_labels()])
            recovered = data_matrix(repeat, len(sheet)).half()
            compared = out[j : j + len(images)]
            assert torch.equal(recovered[:, 128:], compared[:, 128:])
            if not torch.equal(recovered, compared):
                raise ArithmeticError(("regrouped camera", float((recovered - compared).abs().max())))
            observed += len(images)
    assert torch.isfinite(out).all()
    save_file(
        dict(
            letters=letters,
            keys=torch.tensor(news.astype("<i4")),
            images=out,
            aliases=torch.tensor(aliases.astype("<i4")),
        ),
        str(folder / "atlas.safetensors"),
    )
    return dict(
        new_text=len(news),
        observed=len(raw),
        replayed=observed,
        dimensions=384,
        distinct=int(out.unique(dim=0).size(0)),
        byte_planes=int(np.prod(raw.shape)),
    )


def main(rules, index):
    start = perf_counter()
    cg = cpu()
    if f.OUT.exists() or f.HERE.exists() or rules != f.RULE or sha(ASSETS) != PIN:
        raise ValueError("Use signed first preparation, including the tokenizer")
    teacher.certify(index)
    d.checked(teacher.INDEX)
    source = f.material()
    pins = {
        str(p): sha(p)
        for p in [
            ASSETS,
            CAMERA,
            f.CODE,
            f.SOURCE,
            teacher.PROTOCOL,
            teacher.SOURCE,
            d.SOURCE_CODE,
            teacher.CARD,
            "research/stream_page_index.cpp",
            "research/stream_reply_illustrations.py",
            "research/measure_stream_reply_illustrations.py",
            "radial/stream_folio.py",
            "radial/stream_unlabelled_reader.py",
            "radial/stream_typebank.py",
            "radial/stream_reading_pixels.py",
            "radial/stream_actions.py",
            "radial/stream_optical_words.py",
            "radial/stream_visual_slots.py",
        ]
    }
    reader, idx, old = f.load()
    print("opened", len(idx), flush=True)
    with TemporaryDirectory(dir=d.HERE, prefix="images-") as tmp:
        folder = Path(tmp) / "illustrations"
        folder.mkdir()
        keys, summary = rows(folder, reader, idx, old, source)
        print("programs", summary["steps"], summary["response_images"], flush=True)
        pictures = camera_views(folder, keys, reader.targets)
        assert all(sha(p) == h for p, h in pins.items())
        data = dict(
            training=f.ORIGINAL,
            protocol=rules,
            ordinary=index,
            bindings=pins,
            families_in_source=source["families"],
            tasks=summary,
            observations=pictures,
            files={p.name: sha(p) for p in sorted(folder.iterdir())},
            cost=receipt(cg, start),
        )
        folder.rename(f.HERE)
    write(f.OUT, data)
    print("illustrations", sha(f.OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
