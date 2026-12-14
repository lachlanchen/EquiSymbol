"""Independent scoring from the stored query features, earlier catalogue and original ZIP."""

from collections import Counter, defaultdict
import sys
import time
from zipfile import ZipFile
import numpy as np
from research import stream_oracle_release as panel, stream_oracle_data as data
from research.check_stream_oracle_data import smaller, process
from research.stream_oracle_fit import TAGS, LOCAL, PUBLIC, files, publish
from research.stream_legend import read, sha
from research.grade_stream_oracle import RESULT
from research.compile_stream_oracle import path, SPLIT

CHECK = PUBLIC / "check.json"


def rows(z):
    v = z.astype(np.float64)
    return v / np.sqrt((v * v).sum(1, keepdims=True))


def block_vectors(raw, n):
    # Read the byte format without any serving or compiler helper.
    if len(raw) != 32 * n + 32 * 4 * 256 * 4:
        raise ValueError("unexpected block file")
    v = np.frombuffer(raw, dtype="<f4", count=32768).reshape(32, 256, 4)
    u = np.frombuffer(raw[-32 * n :], dtype=np.uint8).reshape(n, 32)
    return rows(np.hstack([v[i][u[:, i]] for i in range(32)]))


def raw_deck(anchors, registry, m):
    displays = []
    checked = set()
    with ZipFile(data.LOCAL / "HUST-OBC.zip") as z:
        ix = data.members(z)
        groups = defaultdict(list)
        train = list(data.records("train", panel.SOURCE))
        for r in train:
            if r["eligible"]:
                groups[r["category"]].append(r)
        assert list(groups) == anchors["classes"].tolist()
        for g in groups.values():
            displays.extend(g[:5])
        assert len(displays) == len(anchors["train"])
        for j, r in enumerate(displays):
            assert r["index"] == int(anchors["train"][j])
            assert bytes(anchors["source"][j]).hex() == r["sha256"]
        for p, part in (("train", displays), *registry.items()):
            inputs = panel.assets(m, p)
            for r in part:
                b = z.read(ix[r["path"]])
                assert data.digest(b) == r["sha256"]
                view = process(b)[0]
                assert np.array_equal(view, inputs[r["index"]])
                checked.add(r["sha256"])
    return len(checked)


def shots(y, starts, sizes, kind):
    # One row per possible return image. Use independent arithmetic for the group average.
    if kind == "dice":
        return np.maximum.reduceat(y, starts, axis=1)
    return np.log(np.add.reduceat(np.exp(36 * y), starts, axis=1) / sizes) / 36


def check_top(scores, record, mode, s, config, ids_tol=5e-12):
    ids = record[mode + "_rank"][s]
    actual = np.take_along_axis(scores, ids, axis=1)
    prev = record[mode + "_cosines"][s]
    err = float(abs(actual - prev).max())
    assert err < ids_tol and (np.diff(actual, axis=1) <= ids_tol).all()
    # Every listed top five is at least as good as every excluded candidate.
    u = scores.copy()
    np.put_along_axis(u, ids, -np.inf, axis=1)
    assert (u.max(axis=1) - actual[:, -1] <= ids_tol).all()
    if config == "dice":
        assert np.array_equal(ids[:, 0], scores.argmax(1))
    else:
        p = np.exp(36 * actual[:, 0]) / np.exp(36 * scores).sum(axis=1)
        readout = record[mode + "_confidence"][s]
        err = max(err, float(np.max(abs(readout - p * record["historical"][s]))))
        assert err < ids_tol
    return err


def compare_features(a, m):
    out = {}
    support_ix = np.cumsum(np.r_[0, a["sizes"][:-1]])
    first = np.arange(len(a["sizes"]))
    gallery = smaller(panel.assets(m, "train")[a["train"]])
    lookup = np.load(SPLIT / "full-mapping.npy")
    old = np.load(SPLIT / "bank.npz")["classes"]
    indices = dict(zip(lookup, np.arange(len(lookup)), strict=True))
    take = [indices[k] for k in old]
    for t in (*TAGS, "dice"):
        peak = 0.0
        raw_ties = Counter()
        checked = 0
        returned = 0
        if t == "dice":
            bank = np.unpackbits(gallery, axis=1).astype(np.float32)
        else:
            with np.load(LOCAL / panel.bookname("val", t)) as z:
                bank = rows(z["support_features"])
            tables = {
                "literal": rows(np.load(files(t)[2])[take]),
                "short": block_vectors(path(t).read_bytes(), len(old)),
            }
            radii = np.sqrt(np.square(tables["short"] - tables["literal"]).sum(1))
        for part in panel.SPLITS:
            with np.load(LOCAL / panel.bookname(part, t)) as z:
                rec = {k: z[k] for k in z.files}
            if t == "dice":
                q = np.unpackbits(smaller(panel.assets(m, part)), axis=1).astype(np.float32)
            else:
                q = rows(rec["directions"])
            assert len(q) == m["counts"][part]["total"]
            for s in panel.chunks(len(q), 160):
                k = q[s] @ bank.T
                if t == "dice":
                    k = (
                        2
                        * k.astype(np.float64)
                        / np.maximum(1, q[s].sum(1)[:, None] + bank.sum(1)[None, :])
                    )
                for mode in ["first", "five"]:
                    if mode == "first":
                        similarity = k[:, support_ix]
                        offsets = first
                        n = np.ones_like(first)
                    else:
                        similarity = k
                        offsets = support_ix
                        n = a["sizes"]
                    scores = shots(similarity, offsets, n, t)
                    peak = max(peak, check_top(scores, rec, mode, s, t))
                    slots = rec[mode + "_rank"][s, 0]
                    maxima = np.maximum.reduceat(similarity, offsets, axis=1)
                    j = rec[mode + "_support"][s]
                    assert np.all(
                        np.abs(maxima[np.arange(len(j)), slots] - similarity[np.arange(len(j)), j])
                        < 5e-12
                    )
                    idx = support_ix[j] if mode == "first" else j
                    assert np.array_equal(a["source"][idx], rec[mode + "_sha256"][s])
                    raw_ties[mode] += int((scores.argmax(1) != slots).sum())
                    checked += len(j)
                    returned += len(j)
                if t != "dice":
                    for mode, tm in tables.items():
                        v = q[s] @ tm.T
                        peak = max(peak, check_top(v, rec, mode, s, t))
                        best = rec[mode + "_rank"][s, 0]
                        raw_ties[mode] += int((v.argmax(1) != best).sum())
                        checked += len(v)
                        if mode == "short":
                            lower = v[np.arange(len(v)), best] - radii[best]
                            up = v + radii
                            up[np.arange(len(v)), best] = -np.inf
                            assert np.all(abs(lower - up.max(1) - rec["certificate_margin"][s]) < 5e-12)
        out[t] = dict(
            cells=checked, addresses=returned, max_difference=peak, formula_argmax_differences=raw_ties
        )
        print(t, out[t], flush=True)
    return out, old


def threshold(values, hits):
    # Traverse bins in descending order, retaining the last feasible boundary.
    groups = defaultdict(list)
    for v, y in zip(values, hits, strict=True):
        groups[float(v)].append(int(y))
    n = ok = 0
    boundary = None
    for v in sorted(groups, reverse=True):
        n += len(groups[v])
        ok += sum(groups[v])
        if 20 * ok >= 19 * n:
            boundary = v
    return boundary


def confirm(signed, arm, ids, diff, spec):
    keys = sorted(set(ids.tolist()))
    ns = Counter(ids)
    denominators = np.asarray([ns[i] for i in keys], np.int64)
    num = Counter()
    for key, value in zip(ids, diff, strict=True):
        num[key] += int(value)
    numerators = np.asarray([num[k] for k in keys], np.int64)
    assert spec["gains"] == int((diff > 0).sum()) and spec["losses"] == int((diff < 0).sum())
    assert spec["categories"] == len(keys) and spec["images"] == len(ids)
    assert abs(spec["delta"] - sum(num.values()) / len(ids)) < 1e-14
    assert abs(spec["equal_identity"] - np.mean(numerators / denominators)) < 1e-14
    r = np.random.Generator(np.random.PCG64(20261214))
    estimates = []
    for _ in range(40):
        picks = r.integers(0, len(keys), size=(250, len(keys)))
        estimates.extend(
            (np.take(numerators, picks).sum(1) / np.take(denominators, picks).sum(1)).tolist()
        )
    assert np.allclose(np.percentile(estimates, [2.5, 97.5]), spec["interval"], rtol=0, atol=1e-13), (
        signed,
        arm,
    )


def votes(a, old, registry, output):
    labels = np.asarray(read(data.PREVIOUS / "alphabet.json"))[old]
    stats = {}
    for part in panel.SPLITS:
        docs = registry[part]
        result = output["scores"][part]
        ledger = LOCAL / (part + "-judgments.npz")
        if sha(ledger) != result["ledger"]:
            raise ValueError("changed results")
        with np.load(ledger) as zz:
            original = {k: zz[k] for k in zz.files}
        ids = np.asarray([r["category"] if r["category"] is not None else -1 for r in docs])
        scope = {
            key: np.array([ok(r) for r in docs])
            for key, ok in {
                "full": lambda r: True,
                "enrolled": lambda r: r["eligible"] and r["enrolled"],
                "strict": lambda r: r["eligible"],
                "all_names": lambda r: r["literal"] is not None,
                "unambiguous": lambda r: r["eligible"] and r["literal"] is not None,
                "known": lambda r: r["eligible"] and r["training"] > 0,
                "unlinked": lambda r: r["eligible"] and not r["enrolled"],
                "outside": lambda r: r["eligible"] and r["literal"] is not None and not r["training"],
            }.items()
        }
        gold = np.asarray([r["literal"] or "" for r in docs])
        successes = {}
        for t in (*TAGS, "dice"):
            with np.load(LOCAL / panel.bookname(part, t)) as z:
                for k in panel.KEYS if t != "dice" else panel.KEYS[:2]:
                    key = t + "." + k
                    ref = k in ("first", "five")
                    rank = z[k + "_rank"]
                    truth = (
                        (a["classes"][rank] == ids[:, None]) if ref else (labels[rank] == gold[:, None])
                    )
                    correct = truth[:, 0]
                    successes[key] = correct.astype(np.int16)
                    assert np.array_equal(original[key + ".exact"], correct)
                    take = np.zeros(len(docs), bool)
                    if t != "dice":
                        bound = output["thresholds"][key]
                        p = z[k + "_confidence"]
                        primary = scope["enrolled" if ref else "unambiguous"]
                        if part == "val":
                            assert threshold(p[primary], correct[primary]) == bound
                        if bound is not None:
                            take = p >= bound
                    assert np.array_equal(original[key + ".accept"], take)
                    if part == "unassigned":
                        if t != "dice":
                            assert int(take.sum()) == result["arms"][t][k]["assigned"]
                        continue

                    def tally(group, report):
                        assert int(group.sum()) == report["total"]
                        if not group.any():
                            return
                        assert (
                            int(correct[group].sum()) == report["correct"]
                            and int(truth[group].any(1).sum()) == report["top5"]
                        )
                        if t != "dice":
                            assert report["accepted"] == int((take & group).sum()) and report[
                                "correct_accepted"
                            ] == int((take & group & correct).sum())

                    for section, figures in result["arms"][t][k].items():
                        if section == "by_source":
                            for letter, group in figures.items():
                                tally(
                                    scope["enrolled" if ref else "known"]
                                    & np.array([r["source"] == letter for r in docs]),
                                    group,
                                )
                        elif section != "certified":
                            tally(scope[section], figures)
        for pair_id, pair in result["paired"].items():
            fields = pair_id.split(".")
            if len(fields) == 3:
                seed = fields[0][-1]
                left = "guided-" + seed + "." + fields[1]
                right = "native-" + seed + "." + fields[1]
                use = scope[fields[2]]
            else:
                t, contrast = fields
                x, y, subset = {
                    "compression": ("short", "literal", "known"),
                    "more": ("five", "first", "enrolled"),
                    "overlap": ("five", "dice", "enrolled"),
                }[contrast]
                left = t + "." + x
                right = t + "." + y if y != "dice" else "dice.five"
                use = scope[subset]
            confirm(part, pair_id, ids[use], (successes[left] - successes[right])[use], pair)
        stats[part] = dict(votes=len(docs) * len(successes), contrasts=len(result["paired"]))
        print(part, stats[part], flush=True)
    return stats


def main(pin, result):
    if not __debug__ or CHECK.exists() or sha(RESULT) != result:
        raise ValueError("invalid recount")
    start = time.perf_counter()
    release, a, meta = panel.checked(pin)
    report = read(RESULT)
    if report["answers"] != pin or report["source"] != release["source"]:
        raise ValueError("wrong responses")
    registry = {p: list(data.records(p, panel.SOURCE)) for p in panel.SPLITS}
    n = raw_deck(a, registry, meta)
    metrics, names = compare_features(a, meta)
    grades = votes(a, names, registry, report)
    assert sum(r["cells"] for r in metrics.values()) == sum(r["votes"] for r in grades.values())
    publish(
        CHECK,
        dict(
            answers=pin,
            result=result,
            raw_distinct=n,
            features=metrics,
            grades=grades,
            seconds=time.perf_counter() - start,
            bindings={
                p: sha(p)
                for p in (
                    "research/verify_stream_oracle.py",
                    "research/check_stream_oracle_data.py",
                    "research/grade_stream_oracle.py",
                )
            },
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
