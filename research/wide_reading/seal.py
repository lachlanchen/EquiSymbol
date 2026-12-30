"""Replay every answer location, decision and original crop on both inputs."""

from zipfile import ZipFile
import sys
import numpy as np
from research.reading_volume.seal import Reader as Original, outputs, listening
from . import emit as e, study as s
from .study import c


class Reader(Original):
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
            modes = ("uniform", "sweep") if shift else e.MODES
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
                        set(info["timed"]) == {"uniform", "match"}
                        and min(info["timed"].values()) > 0
                    )
                    assert set(info["replicas"]) == {"uniform", "match"}
                    for m, values in info["replicas"].items():
                        assert set(values) == {
                            "probability",
                            "log_partition",
                            "bank_mass",
                        }
                        for key, (a, b) in values.items():
                            assert (
                                a == row["answers"][m]["decision"][key]
                                and np.isfinite([a, b]).all()
                            )
                            self.replica = max(
                                getattr(self, "replica", 0.0), abs(a - b)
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
        s.R / "render.py",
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
    assert counts["complete"] + counts["unavailable"] == e.reserve.COUNTS[lang][1] * 8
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
        replica_drift=getattr(probe, "replica", None),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
