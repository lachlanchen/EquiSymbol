"""Recount the actual CPU boxes. A changed location is never silently assigned a GPU grade."""

from collections import Counter
from time import perf_counter
import sys
import numpy as np

from research.check_stream_tablet_camera import RECORDS, PUBLIC
from research.check_stream_locator import signed_rows
from research.stream_localization import retained, overlap, pairing
from research.stream_rubbings import cpu, receipt, verify, sha, write
from research.stream_exam_kit import load_rows


def grade(before):
    t = perf_counter()
    cg = cpu()
    dest = PUBLIC / "cpu.json"
    if dest.exists():
        raise FileExistsError("existing grade")
    release = verify(PUBLIC / "replay.json", before)
    rows = list(load_rows(RECORDS, release["decisions"]))
    assert len(set(r["key"] for r in rows)) == len(rows) == 30
    refs = signed_rows("test")
    assert set(refs) == {r["key"] for r in rows}
    counts = Counter()
    for r in rows:
        ref = refs[r["key"]]
        coords = np.asarray(r["locations"]).reshape(-1, 6)
        labels = np.asarray(r["classes"], dtype=int)
        assert len(labels) == len(coords)
        counts["targets"] += len(ref["boxes"])
        if not len(labels):
            continue
        # Recovery of the proposal order. Report exact score ties in that order.
        ind = np.argsort(-coords[:, 5], kind="stable")
        counts["equal_scores"] += int((np.diff(coords[ind, 5]) == 0).sum())
        active = retained(coords[:, :4], ref["views"])
        ind = ind[active[ind]]
        gt = [b["box"] for b in ref["boxes"]]
        y = np.asarray([b["label"] for b in ref["boxes"]])
        a, b = pairing(overlap(gt, coords[ind, :4]), at=0.5)
        counts.update(
            photos_returned=1,
            accepted_targets=len(y),
            all_boxes=len(labels),
            inside=len(ind),
            matched=len(a),
            exact=int((y[a] == labels[ind[b]]).sum()),
        )
    assert counts["targets"] == 2900 and counts["all_boxes"] == release["slots"]
    for k in ["targets", "inside", "matched"]:
        counts["exact_over_" + k] = counts["exact"] / counts[k]
    write(
        dest, dict(replay=before, program=sha(__file__), metrics=dict(counts), resources=receipt(cg, t))
    )
    print(sha(dest), counts)


if __name__ == "__main__":
    grade(*sys.argv[1:])
