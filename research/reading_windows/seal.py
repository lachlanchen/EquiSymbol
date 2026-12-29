"""Verify scores, original image rectangles and all returned tapes before scoring."""

import sys
from collections import Counter
from io import BytesIO
from math import ceil, exp, isclose, isfinite, log
from zipfile import ZipFile

from PIL import Image

from radial.ilm.paper import BookInput
from radial.stream_folio import Folio, Glyph
from research.paired_support import study as paired
from research.visual_dialogue.responses import replay
from research.visual_evidence import grade as older

from . import emit as e
from . import study as s
from .study import c


def pins():
    return [
        *e.inputs(),
        s.R / "seal.py",
        "research/grade_stream_glance.py",
        "research/visual_reading/replay.py",
        "research/visual_evidence/grade.py",
        "radial/ilm/paper.py",
        *(s.path(e.name(k)) for k in e.COMPARATORS),
    ]


def chain(source, digests):
    """No reference file opened here. All inference must close first."""
    book = s.read("pictures", source)
    reserve = s.read("reserve", book["reserve"])
    assert reserve["qualified"] and book["quantity"] == len(reserve["addresses"])
    s.file(reserve, "sources.gz")
    for path in book["files"]:
        s.file(book, path)
    cal = s.read("calibrate", book["calibrate"])
    release = c.read(s.file(cal, "release.json"))
    for name in s.ARMS:
        event = s.read(name, cal[name])
        assert event["verified"] and event["plan"]["samples"] == 3 * 162549
        assert event["terminal"] != event["initial"]
        assert release["training"][name] == cal[name]
        assert event["files"][name + ".safetensors"] == release["arms"][name]["state"]
        s.file(event, name + ".safetensors")
    earlier = c.read(paired.W / paired.PIN, s.SUPPORT)
    outputs = {}
    assert tuple(sorted(digests)) == tuple(sorted(e.COMPARATORS))
    for name in e.COMPARATORS:
        run = s.read(e.name(name), digests[name])
        assert run["arm"] == name and run["pictures"] == source
        if name == e.REFERENCE:
            assert (
                run["system"]["spatial"] is None
                and run["system"]["components"]["backbone"] == 8767123696
            )
        else:
            expected = (
                earlier["cuts"]["paired"]
                if name == "frozen"
                else release["arms"][name]["cuts"]
            )
            assert run["system"]["cuts"] == expected and run["system"]["graphs"] > 0
            assert run["system"]["pin"] == (
                s.SUPPORT if name == "frozen" else cal["files"]["release.json"]
            )
        assert set(run["batches"]) == set(e.labels(name))
        assert set(run["files"]) == {
            k for label in e.labels(name) for k in e.files(name, label)
        }
        for k in run["files"]:
            s.file(run, k)
        outputs[name] = run
    return book, outputs


def accepted(n, q, rows, arm, cuts):
    """Recompute the schedule and MAP decision independently of the window module."""
    assert 1 <= n <= 4096 and 1 <= q <= 256
    w = min(n, 960 - q)
    j = 0 if n == w else ceil((n - w) / (w - 191))
    assert len(rows) == j + 1
    starts = [int((n - w) * i / max(1, j)) for i in range(j + 1)]
    ends = [0] + [(a + w - 95 + b) // 2 for a, b in zip(starts, starts[1:])] + [n]
    candidates = []
    weights = []
    for k, record in enumerate(rows):
        assert all(isfinite(a) for a in record)
        if arm == "frozen":
            i, h, p, yes, wrong, absent, en, zh = record
            assert (
                starts[k] <= i < h <= starts[k] + w
                and 0 < h - i <= 96
                and 0 < p <= 1.00001
            )
            channel = int(en < zh)
            value = yes - absent
            cut = cuts[channel]["threshold"]
            candidates.append((value - cut, -k, value, cut, channel, i, h, p))
        else:
            ix, conf, logit, en, zh = record
            assert int(ix) == ix and conf <= 1e-5
            pos, offset = divmod(int(ix), 96)
            i = pos - q + starts[k]
            h = i + offset + 1
            assert ends[k] <= i < ends[k + 1] and i < h <= min(starts[k] + w, n)
            weight = (ends[k + 1] - ends[k]) / n
            score = logit + log(weight) + min(conf, 0)
            channel = int(rows[0][4] > rows[0][3])
            candidates.append((score, -k, score, cuts[channel], channel, i, h, None))
            weights.append(weight * exp(logit))
    _, win, r, t, lang, i, h, p = max(candidates)
    empty = 1 / (1 + sum(weights)) if weights else None
    return dict(
        best=-win,
        rank=r,
        threshold=t,
        channel=lang,
        left=i,
        right=h,
        probability=p if p is not None else empty * exp(r),
        probability_empty=empty,
        released=r >= t,
    )


def verify_native(row, archive, seen, arm, cuts, raw, ask, painter):
    def decode(h):
        b = archive.read(h)
        assert c.digest(b) == h
        seen.add(h)
        return older.picture(b)

    record = accepted(row["n"], row["q"], row["rows"], arm, cuts)
    for k, v in record.items():
        if isinstance(v, float):
            assert isclose(v, row[k], rel_tol=1.0e-10, abs_tol=1.0e-14)
        else:
            assert row[k] == v
    assert len(ask) == row["q"]
    a, b = row["left"], row["right"]
    assert 0 <= a < b <= row["n"] and b - a <= 96
    assert row["picture"] == (row["view"] != "typed")
    if row["picture"]:
        with Image.open(BytesIO(raw)) as file:
            im = file.convert("RGBA")
        assert len(row["boxes"]) == b - a
        assert all(
            0 <= l < r <= im.width and 0 <= top < bottom <= im.height
            for l, top, r, bottom in row["boxes"]
        )
        ink = Folio(tuple(Glyph.from_image(im.crop(box)) for box in row["boxes"]))
    else:
        assert row["boxes"] is None and len(raw) == row["n"]
        ink = Folio(painter.stream(raw[a:b]).blind().visual.cells)
    assert len(ink) == b - a and ink == decode(row["original"])
    visual = decode(row["working"])
    name = older.decoder(visual.cells)
    assert row["spelling"] == name.text and row["holes"] == list(name.holes)
    assert len(visual) == len(ink)
    return b - a


def verify_repeat(first, second, statistics):
    """Require identical marks and decisions. Record any rounding in the log partition."""
    assert first.keys() == second.keys()
    variable = {"elapsed", "probability", "rank", "rows"}
    assert all(first[k] == second[k] for k in first.keys() - variable)
    if not first["failure"]:
        # Both runs are checked against their own saved interval scores below.
        for x, y in zip(first["rows"], second["rows"], strict=True):
            assert len(x) == len(y) == 5 and x[0] == y[0] and x[2:] == y[2:]
            delta = abs(x[1] - y[1])
            assert delta <= 2**-20
            if delta:
                statistics["rounded_views"] += 1
                statistics["max_logp_difference"] = max(
                    statistics["max_logp_difference"], delta
                )
        for k in ("probability", "rank"):
            assert abs(first[k] - second[k]) <= 2**-20
    statistics["matches"] += 1


def verify(book, run, arm, label, checks):
    records, archive = e.files(arm, label)
    seen = set()
    n = Counter()
    painter = BookInput("trained") if label == "new" else None
    key = None
    previous = s.rows(run, records)
    with ZipFile(s.file(run, archive)) as z:
        for (before, paper, ask), row in zip(
            e.requests(book, arm, label), previous, strict=True
        ):
            assert all(row[k] == v for k, v in before.items())
            assert 0 < row["elapsed"] < 600
            n["questions"] += 1
            key = (row["id"], row["view"])
            if label == "time":
                checks[key] = row
            if label == "full" and key in checks:
                verify_repeat(checks.pop(key), row, n)
            if row["failure"]:
                assert not any(k in row for k in ("released", "original", "record"))
                n["failed"] += 1
            elif arm == "general":
                assert row["limit"] == e.prior.LIMIT
                assert isinstance(row["marks"], int) and len(row["raw_marks"]) == 64
                out = replay(z, dict(row, marks=row["raw_marks"]), seen)
                n["cap"] += int(out.stop == "cap")
                n["valid"] += int(row["record"]["valid"])
            else:
                n["marks"] += verify_native(
                    row, z, seen, arm, run["system"]["cuts"], paper, ask, painter
                )
                n["views"] += len(row["rows"])
                n["multi"] += len(row["rows"]) > 1
                n["offered"] += row["released"]
            if n["questions"] % 4096 == 0:
                print(arm, label, n["questions"], flush=True)
        assert n["questions"] == e.size(book, arm, label)
        members = {h + (".eqg" if arm == "general" else "") for h in seen}
        assert (
            len(z.namelist()) == len(members) == run["batches"][label]["packets"]
            and set(z.namelist()) == members
        )
        if label == "full":
            assert not checks and n["matches"] == 256
    print(arm, label, dict(n), flush=True)
    return dict(n)


def main(source, *states):
    t, b = s.begin("seal", *pins())
    digests = dict(zip(e.COMPARATORS, states, strict=True))
    book, runs = chain(source, digests)
    audit = {}
    for arm, run in runs.items():
        checks = {}
        audit[arm] = {
            label: verify(book, run, arm, label, checks) for label in e.labels(arm)
        }
    s.finish("seal", t, b, verified=True, pictures=source, runs=digests, audit=audit)


if __name__ == "__main__":
    main(*sys.argv[1:])
