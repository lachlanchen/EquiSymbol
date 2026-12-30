"""Check the entire document reading, starting from authenticated page pixels."""

from collections import Counter
import math
import sys
from zipfile import ZipFile

import numpy as np
from equisymbol import visual_terms, window_reader
from research.stream_camera import seal as outputs
from . import emit as e, study as s
from .study import c


def reduce_keys(rows):
    upper, _, punct, blank = visual_terms.alphabet()
    lookup = {}
    for field in rows:
        pack = []
        for glyph in field.cells:
            k = visual_terms.key(glyph)
            if k in punct or k == blank:
                continue
            v = upper.get(k, k)
            pack.append(chr(lookup.setdefault(v, len(lookup) + 1)))
        yield "".join(pack)


def support(question, parcels, counts):
    # Independent string search for each prefix, including overlaps.
    reduced = "\0".join(parcels)
    lengths = []
    votes = [k / sum(counts) for k in counts]
    total = 1
    table = []
    for j in range(len(question)):
        a, b = 0, len(question) - j + 1
        while b > a + 1:
            step = (a + b) // 2
            if question[j : j + step] in reduced:
                a = step
            else:
                b = step
        lengths.append(a)
        freqs = [0 for _ in parcels]
        if a:
            token = question[j : j + a]
            for i, m in enumerate(parcels):
                v = m.find(token)
                while v >= 0:
                    freqs[i] += 1
                    v = m.find(token, v + 1)
            count = sum(freqs)
            assert count
            for i, value in enumerate(freqs):
                votes[i] += value * a * a / count
            total += a * a
        table.append(freqs)
    return lengths, table, [v / total for v in votes]


def listening(summary, question, fields):
    marks = [len(t) for t in fields]
    q, *strings = reduce_keys([question, *fields])
    a, b, prior = support(q, strings, marks)
    assert summary["length"] == a and summary["starts"] == b
    np.testing.assert_allclose(summary["weights"], prior, atol=2e-13, rtol=0)
    assert len(summary["readings"]) == len(fields)
    for evidence, tape in zip(summary["readings"], fields, strict=True):
        assert evidence["size"] == len(tape)
        frames = window_reader.windows(len(tape), len(question))
        assert len(frames) == evidence["windows"] and len(evidence["words"]) == 8
        left, right = evidence["start"], evidence["end"]
        (owner,) = [k for k in frames if k.first <= left < k.stop]
        owner.address(left, right)
        assert evidence["total"] + 1e-5 >= evidence["peak"]


def selected(mode, summary):
    n = len(summary["weights"])
    if mode == "match":
        assert 0 <= summary["match"] < n
        return [summary["match"]]
    if mode == "first":
        return [0]
    if mode in ("one", "three"):
        order = sorted(range(n), key=lambda i: -summary["weights"][i])
        return sorted(order[: 1 if mode == "one" else 3])
    assert mode in ("uniform", "sweep")
    return list(range(n))


def probability(mode, answer, report):
    mass = answer["decision"]
    group = selected(mode, report)
    assert group == mass["order"]
    selected_rows = [report["readings"][i] for i in group]
    assert answer["windows"] == sum(x["windows"] for x in selected_rows)
    p = (
        [x["size"] for x in selected_rows]
        if mode == "uniform"
        else [report["weights"][j] for j in group]
    )
    # The original reduction uses log space. Independently rescale to the
    # largest logit and sum positive terms with compensated arithmetic.
    base = max(max(row["total"], *row["words"]) for row in selected_rows)
    span_total = 0.0
    peak = []
    alternatives = []
    for bias, row in zip(p, selected_rows, strict=True):
        span_total += bias * math.exp(row["total"] - base)
        peak.append(bias * math.exp(row["peak"] - base))
        alternatives.append([bias * math.exp(word - base) for word in row["words"]])
    bank = list(map(math.fsum, zip(*alternatives, strict=True)))
    total = span_total + math.fsum(bank)
    if mass["word"] is None:
        where = group.index(mass["page"])
        record = selected_rows[where]
        assert (record["start"], record["end"]) == (mass["start"], mass["end"])
        value = peak[where]
    else:
        assert mass["start"] is mass["end"] is mass["page"] is None
        assert 0 <= mass["word"] < 8
        value = bank[mass["word"]]
    assert value + max(peak + bank) * 1e-10 >= max(peak + bank)
    delta = max(
        abs(math.log(total / sum(p)) + base - mass["log_partition"]),
        abs(math.fsum(bank) / total - mass["bank_mass"]),
        abs(min(1, value / total) - mass["probability"]),
    )
    assert delta < 1e-9
    return delta


class Reader:
    def __init__(self, zip):
        self.checked = outputs.Packets(zip)
        self.n = Counter()
        self.repeat = dict(probability=0.0, log_partition=0.0, bank_mass=0.0)
        self.bank = outputs.bank()
        self.delta = 0.0

    def check_answer(self, record, answer, mode, info, fields, positions, cuts, images):
        self.n[answer["stop"]] += 1
        if answer["stop"] == "unavailable":
            assert info.get("reason")
            return
        assert answer["stop"] == "complete"
        self.delta = max(self.delta, probability(mode, answer, info))
        result = answer["decision"]
        ink = self.checked.check(answer, "ink", True)
        raw = self.checked.check(answer, "source", True)
        if result["word"] is not None:
            assert raw == ink
            assert answer["boxes"] is answer["page"] is None
            assert answer["ink"]["sha"] == self.bank[result["word"]]
            self.n["learned"] += 1
        else:
            j = result["page"]
            where = positions[j]
            assert answer["page"] == where
            a, b = result["start"], result["end"]
            assert 0 <= a < b <= len(fields[j]) and ink.cells == fields[j].cells[a:b]
            if cuts[j] is None:
                assert raw == ink and answer["boxes"] is None
            else:
                boxes = cuts[j][a:b]
                assert answer["boxes"] == boxes
                assert raw == outputs.crop(images[where], boxes)
                self.n["pixel_marks"] += len(ink)
            self.n["quoted"] += 1

    def document(self, inputs, docs, i, record):
        assert record["opened"] >= 0 and record["transport"] >= 0
        doc = docs[i]
        assert (record["language"], record["key"], record["index"]) == (
            doc["language"],
            doc["key"],
            i,
        )
        assert record["inputs"] == len(inputs)
        missing = [d["index"] for d in record["missing"]]
        positions = [d["index"] for d in record["pages"]]
        assert sorted(positions + missing) == list(
            range(len(inputs))
        ) and positions == sorted(positions)
        fields = []
        cuts = []
        images = {}
        for page in record["pages"]:
            j = page["index"]
            tape = self.checked.check(page, "marks", False)
            fields.append(tape)
            raw = inputs[j]
            if isinstance(raw, str):
                expected = e.engine.capture(None, raw, 4096)
                assert page["cuts"] is None and tape == expected.visual.strip_labels()
                cuts.append(None)
            else:
                picture = outputs.photo(raw)
                images[j] = picture
                xy = np.frombuffer(self.checked(page["cuts"]), dtype="<i4").reshape(
                    len(tape), 6
                )
                boxes = outputs.bounds(xy[:, :4].copy().tobytes(), len(tape), picture)
                assert set(xy[:, 5]) <= {0, 1}
                assert np.all((xy[:, 5] == 0) | (xy[:, 4] == 0))
                cuts.append(boxes)
        self.n.update(dict(documents=1, fields=len(fields), missing=len(missing)))
        ordered = [(False, q) for q in doc["questions"]] + [
            (True, q) for q in docs[i - 1]["questions"]
        ]
        for pos, ((shift, q), row) in enumerate(
            zip(ordered, record["records"], strict=True)
        ):
            assert (row["other"], row["id"], row["position"], row["question"]) == (
                shift,
                q["id"],
                q["position"],
                q["key"],
            )
            info = row["report"]
            modes = ("sweep",) if shift else e.MODES
            assert set(row["answers"]) == set(modes)
            if "reason" in info:
                assert all(a["stop"] == "unavailable" for a in row["answers"].values())
            else:
                assert all(a["stop"] == "complete" for a in row["answers"].values())
                query = self.checked.check(info, "query", False)
                assert (
                    query
                    == e.engine.capture(None, q["text"], 256).visual.strip_labels()
                )
                assert min(info["times"].values()) >= 0
                if i < 12 and pos == 0:
                    assert (
                        set(info["timed"]) == {"sweep", "three"}
                        and min(info["timed"].values()) > 0
                    )
                    assert set(info["replicas"]) == set(info["timed"])
                    for mode, observation in info["replicas"].items():
                        assert set(observation) == set(self.repeat)
                        for key, (original, replay) in observation.items():
                            assert (
                                math.isfinite(replay)
                                and original == row["answers"][mode]["decision"][key]
                            )
                            self.repeat[key] = max(
                                self.repeat[key], abs(original - replay)
                            )
                    self.n["measured"] += 1
                else:
                    assert not info["timed"]
                listening(info, query, fields)
            for mode, out in row["answers"].items():
                self.check_answer(row, out, mode, info, fields, positions, cuts, images)


def main(stage, pin):
    assert stage in e.RUNS
    t, b = s.begin(
        "audit-" + stage,
        s.R / "seal.py",
        s.R / "emit.py",
        s.R / "reserve.py",
        s.R / "print_pages.py",
        outputs.s.R / "seal.py",
        c.check(s.path(stage), pin),
    )
    doc = s.read(stage, pin)
    camera, lang = stage.split("-")
    assert camera == doc["arm"] and lang == doc["language"]
    original, articles, layout = e.open_inputs(doc["roster"], lang)
    with ZipFile(s.file(original, e.printout.IMAGES)) as source, ZipFile(
        s.file(doc, stage + ".zip")
    ) as package:
        probe = Reader(package)
        for i, (article, plan, record) in enumerate(
            zip(articles, layout, s.rows(doc, stage + ".jsonl.gz"), strict=True)
        ):
            raw = list(e.pages(article, plan, None if camera == "typed" else source))
            probe.document(raw, articles, i, record)
            if i % 16 == 15:
                print(i + 1, dict(probe.n), flush=True)
        assert (
            set(package.namelist()) == probe.checked.keys
            and len(package.infolist()) == len(probe.checked.keys) == doc["blobs"]
        )
    counts = probe.n
    assert counts["documents"] == len(articles)
    assert counts["complete"] + counts["unavailable"] == e.reserve.COUNTS[lang][1] * 7
    assert counts["quoted"] + counts["learned"] == counts["complete"]
    assert all(counts[k] == v for k, v in doc["counts"].items())
    assert probe.checked.n["answered_pixels"] == 2 * counts["complete"]
    s.finish(
        "audit-" + stage,
        t,
        b,
        source=pin,
        model=doc["model"],
        roster=doc["roster"],
        camera=doc["camera"],
        counts=counts,
        checks=probe.checked.n,
        verified=True,
        drift=probe.delta,
        repeat=probe.repeat,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
