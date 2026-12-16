"""Authenticated output, error and measurement paths on public synthetic pages."""

from hashlib import sha256
import json
from zipfile import ZipFile
import pytest
import torch

from research.visual_reading import emit as e, requests as q
from research.stream_legend import sha

from test_visual_language import files, system  # noqa: F401


def case():
    return dict(
        id="sample",
        key="en-news",
        questions=["What is blue?", "What comes first?"],
        passage="Science follows evidence. The sky is blue after the rain.",
    )


def stream(press, d, view):
    image, _ = press.fonts[d["key"][:2]].print(d["passage"])
    body = e.r.encode(image, view)
    return body, sha256(body).hexdigest()


@pytest.mark.skipif(not q.BODIES.exists(), reason="requires the private source preparation")
def test_consistent_sources():
    assert all(sha(k) for k in e.CODE)
    assert q.binding()["first"] == 16
    assert sha(q.OUT) == "1e6fd5ee859eac30aab62e394566a5c1565519ed9f889a1ff54e8725f852b776"
    docs, roster = q.inputs(sha(q.OUT))
    assert len(roster) == 512
    assert len(docs) == 3072
    for cohort in e.STUDIES.values():
        records = [
            dict(id=i, key=k, questions=["Question one", "Question two"])
            for k in e.r.NAMES
            for i in range(cohort.count // 4)
        ]
        images = [dict(id=doc["id"], clean="c", jpeg="j") for doc in records]
        rows = [list(e.work(cohort, records, images, camera)) for camera in cohort.names]
        if cohort.tag == "prior":
            assert sum(map(len, rows)) == 4096 and all(not rec["clock"] for rr in rows for rec in rr)
            continue
        assert sum(map(len, rows)) == 10240
        expected = [
            (doc["format"], doc["slot"], doc["key"]) for _, i in q.sweeps(docs) for doc in (docs[i],)
        ]
        assert len(expected) == 768
        for rr in rows:
            assert [(rr[i]["format"], rr[i]["slot"], rr[i]["key"]) for _, i in q.sweeps(rr)] == expected


@pytest.mark.parametrize("v", ["clean", "jpeg", "glyph"])
def test_observation(tmp_path, v, system):  # noqa: F811
    press = e.large.Press()
    doc = case()
    blob, h = stream(press, doc, "clean" if v == "glyph" else v)
    meta = dict(
        key=doc["key"],
        id=doc["id"],
        camera="local",
        slot=1,
        condition="aligned",
        format=v,
        raster=(None if v == "glyph" else h),
    )
    with ZipFile(tmp_path / "pictures.zip", "w") as p, ZipFile(
        tmp_path / "scans.zip", "w"
    ) as s, ZipFile(tmp_path / "answers.zip", "w") as a:
        p.writestr(h, blob)
        archives = p, s, a, set(), set()
        cache = {}
        one, two = [
            e.collect(system, torch.device("cpu"), meta, doc, press, archives, cache, False)
            for _ in range(2)
        ]
        assert one["reply"] == two["reply"]
        assert 0 < one["physical"] <= one["ns"] and 0 < two["physical"] <= two["ns"]
        x = one["reply"]
        assert x["error"] is None and 1 <= x["right"] - x["left"] <= 96
        assert len(archives[-2]) == 1 and len(archives[-1]) in (1, 2)
        assert len(json.loads(s.read(x["scan"])).get("boxes", [])) > 0 or v == "glyph"
        assert x["evidence"] == sha256(a.read(x["evidence"])).hexdigest()
        assert x["spelling"] is not None or x["holes"]


def test_accounted_failures(system):  # noqa: F811
    from PIL import Image

    device = torch.device("cpu")
    _, failure, result, clock = e.query(
        system, "How?", Image.new("L", (310, 78), 255), "aligned", device
    )
    assert failure["error"] == "camera" and not result and clock["physical"] > 0
    _, failure, result, _ = e.query(system, "How?", "word" * 240, "erased", device)
    assert failure["error"] == "width" and not result


def test_independent_replay(tmp_path, system):  # noqa: F811
    from research.visual_reading import replay as x
    from itertools import product
    import json

    press = e.large.Press()
    press.fonts = {k: e.r.Print(k) for k in e.r.FONTS}
    doc = case()
    p = doc["passage"]
    ref = dict(id=doc["id"], key=doc["key"], targets=[[[p.index("sky"), p.index("sky") + 3]], [[0, 7]]])
    names = dict(id=doc["id"])
    groups = []
    price = []
    with ZipFile(tmp_path / "q.zip", "w") as photos, ZipFile(tmp_path / "b.zip", "w") as b, ZipFile(
        tmp_path / "z.zip", "w"
    ) as outputs:
        for v in e.r.VIEWS:
            blob, h = stream(press, doc, v)
            photos.writestr(h, blob)
            names[v] = h
        store = photos, b, outputs, set(), set()
        cache = {}
        for camera, slot, v, mode in product(
            ("local", "joint"), range(2), ("clean", "jpeg", "glyph"), ("aligned", "erased")
        ):
            if v == "glyph" and camera != "local":
                continue
            record = dict(
                key=doc["key"],
                id=doc["id"],
                camera=camera,
                slot=slot,
                condition=mode,
                format=v,
                raster=names.get(v),
            )
            call = e.collect(system, torch.device("cpu"), record, doc, press, store, cache, False)
            call["timing"] = []
            groups.append(json.loads(json.dumps(call)))
        for slot, v in product(range(2), q.FORMATS):
            price.append(
                dict(
                    slot=slot,
                    format=v,
                    timing=[],
                    text=["sky", "Science"][slot],
                    stop="eos" if v != "question" else "limit",
                )
            )

        def get(kind, key):
            z = dict(pages=photos, crops=b, answers=outputs)[kind]
            return x.verify.verified_bytes(z, key)

        def verify():
            return x.assess(e.STUDIES["new"], doc, press, groups, ref, names, price, get)

        out = verify()
        assert len(out["sensors"]) == 4
        assert all(v["exact"] for v in out["scores"]["qwen-clean"])
        assert not any(v["exact"] for v in out["scores"]["qwen-question"])
        assert all(v["reachable"] for v in out["scores"]["glyph"])
        groups[0]["reply"]["spelling"] = "blank"
        with pytest.raises(AssertionError):
            verify()


def test_timing_does_not_substitute_size_for_time():
    from research.visual_reading import grade as g
    import numpy as np

    def item(yes, slot, cost):
        return dict(
            exact=yes,
            strict=yes,
            failed=None,
            reachable=True,
            slot=slot,
            holes=0,
            spelling=yes,
            both_criteria=yes,
            unique=yes,
            eos=True,
            empty=False,
            on_page=True,
            unsupported=False,
            sites=[slot],
            timing=[
                dict(
                    sweep=i,
                    ns=cost,
                    physical=9,
                    identical=True,
                    exact=yes,
                    spelling=yes,
                    both_criteria=yes,
                )
                for i in range(3)
            ],
        )

    docs = []
    for k in e.r.NAMES:
        for i in range(16):
            scores = {}
            for key in ("joint-clean", "joint-jpeg", "local-clean", "local-jpeg", "glyph"):
                scores[key] = [
                    item(not key.startswith("local") or i < slot + 4, slot, 20) for slot in range(2)
                ]
                scores[key + "-erased"] = [item(False, s, 20) for s in range(2)]
            for key in ("clean", "jpeg", "question"):
                scores["qwen-" + key] = [item(key != "question", s, 80) for s in range(2)]
            docs.append(dict(scores=scores, key=k, sensors={}))
    clocks = g.timing(docs)
    all_results = g.summarize(docs, "new", draws=100)
    contrast = "joint-clean/local-clean"
    delta = [1 - 0.5 * ((i < 4) + (i < 5)) for i in range(16)]
    samples = np.transpose(
        [np.array(delta)[g.reference.draws(16, 602920 + j, 100)].mean(1) for j in range(4)]
    )
    assert all_results["comparisons"][contrast]["interval"] == pytest.approx(g.interval(samples.mean(1)))
    board = dict(boards=[dict(uuid="one")])
    native = dict(
        before=board,
        models={x: dict(energy=[board], inventory=dict(total=21156826)) for x in ("joint", "local")},
    )
    gen = dict(energy=[board], parameters=dict(learned=2127532032))

    def compare():
        return g.decide("new", all_results, native, gen, clocks)

    assert compare()["robustness"]
    m = compare()["models"]["joint"]
    assert m["quality"] and m["matched_100x_weights"] and not m["confirmed_100x_latency"]
    assert m["views"]["clean"]["full_ratio"] == 4
    all_results["collections"]["en-news"]["comparisons"]["joint-jpeg/qwen-jpeg"]["interval"][0] = -0.031
    m = compare()["models"]["joint"]
    assert not m["quality"] and not m["matched_100x_weights"]
    assert g.summarize([], "new")["macro"] is None


def test_paired_mask():
    from research.visual_reading import grade as g

    data = []
    for k in e.r.NAMES:
        for i in range(12):
            rec = dict(key=k, sensors={}, scores={})
            for name in ("joint", "local", "rotated", "blocked"):
                for condition in ("", "-erased"):
                    hit = name in ("joint", "rotated") and not condition
                    rec["scores"][name + "-clean" + condition] = [
                        dict(
                            exact=hit,
                            strict=hit,
                            slot=j,
                            failed=None,
                            reachable=True,
                            holes=0,
                            sites=[0],
                            spelling=False,
                            both_criteria=False,
                        )
                        for j in range(2)
                    ]
            data.append(rec)
    study = g.summarize(data, "prior", draws=100)
    gate = g.decide("prior", study, None, None, None)
    assert gate["joint_vs_local"] and not gate["context"]
    assert study["macro"]["joint-clean"]["rate"] == 1
    assert study["macro"]["joint-clean-spelling"]["rate"] == 0
