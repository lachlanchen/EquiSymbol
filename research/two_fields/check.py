"""Recount the physical scan comparison and paired questions after both freezes."""

from collections import Counter
from pathlib import Path
from time import perf_counter
import math
import os
import sys

import numpy as np

from . import reserve as r

SOURCE_PIN = "6a3efc0bd79d834001352dc01ee07ed302116606219d3b62134870887bc43d63"
INDEX = "89c6f57098e17f85c7007e4c5f35677065727fefbdbf2e64b4158e3d88e2df68"
S = r.P / r.SOURCE
N = r.W / r.SOURCE
T = r.P / r.OTHER
W = r.W / r.OTHER
OUT = r.D / "result.json"
METRICS = ("anls", "exact", "literal")
SPECIAL = ("spatial", "original", "flat", "erase", "exchange")
SHARED = ("aligned", "direct", "next", "erased", "exchange")
NAMES = SPECIAL + ("aligned", "direct", "next", "erased", "other")
PAIRS = tuple(
    (a, b)
    for a, control in [
        ("aligned", ("next", "direct", "spatial", "erased", "other")),
        ("spatial", ("original", "flat", "erase", "exchange")),
    ]
    for b in control
)
B = 10000


def references(rows):
    """Read only validation. Match the publisher's fields individually."""
    import pyarrow.parquet as pq

    index = r.read(S / "files.json", INDEX)["pages"]["files"]
    keys = [k for k in index if k.startswith("validation-")]
    assert len(keys) == 6
    columns = [
        "questionId",
        "docId",
        "ucsf_document_id",
        "ucsf_document_page_no",
        "data_split",
        "question",
        "answers",
    ]
    out = []
    for name in keys:
        path = r.confirmed(
            N / "data" / "pages" / (name + ".parquet"), index[name]["sha256"]
        )
        view = pq.ParquetFile(path)
        for batch in view.iter_batches(256, columns=columns, use_threads=False):
            for x in batch.to_pylist():
                z = rows[len(out)]
                assert int(x["questionId"]) == z["id"] and x["data_split"] == "val"
                assert (
                    int(x["docId"]) == z["page"]
                    and int(x["ucsf_document_page_no"]) == z["number"]
                )
                assert (
                    x["ucsf_document_id"] == z["document"]
                    and x["question"] == z["question"]
                )
                assert x["answers"] and all(isinstance(y, str) for y in x["answers"])
                out.append(tuple(x["answers"]))
    if len(out) != len(rows):
        raise ValueError("Invalid quantity of reference rows")
    return out


def edit(a, b):
    if len(b) > len(a):
        a, b = b, a
    frontier = list(range(len(b) + 1))
    for j, c in enumerate(a, 1):
        nxt = [j]
        for i, d in enumerate(b, 1):
            nxt.append(min(frontier[i - 1] + (c != d), frontier[i] + 1, nxt[-1] + 1))
        frontier = nxt
    return frontier[-1]


def measure(text, aliases):
    raw = text or ""
    y = r.normal(raw)
    alternatives = {r.normal(x) for x in aliases}
    exact = bool(y) and y in alternatives
    score = float(exact)
    if y and not exact:
        for x in alternatives:
            n = max(len(x), len(y))
            if abs(len(y) - len(x)) * 2 >= n:
                continue
            d = edit(y, x)
            if 2 * d < n:
                score = max(score, (n - d) / n)
    return dict(anls=score, exact=int(exact), literal=int(bool(y) and raw in aliases))


def native(entry):
    if entry["status"] == "ok":
        assert entry["stop"] == "interval"
        return entry["text"] or ""
    if entry["stop"] != "missing" or entry["text"]:
        raise ValueError("Unknown refusal")
    return ""


def available(entry):
    if entry["failure"]:
        return ""
    raw = entry["observations"]
    seq = [[] for _ in raw["boxes"]]
    for w, _, _, key in raw["runs"]:
        assert 1 <= key <= 94
        seq[w].append(chr(key + 32))
    line = " ".join("".join(w) if w else "\ufffc" for w in seq)
    assert len(line) == entry["length"] and "  " not in line
    return line


def check_release(old_freeze, old_result, shared_freeze, shared_result):
    sig = r.read(S / "freeze.json", old_freeze)
    origin = r.read(S / "result.json", old_result)
    attestation = r.read(T / "freeze.json", shared_freeze)
    pooled = r.read(T / "result.json", shared_result)
    assert all(v["complete"] for v in (sig, origin, attestation, pooled))
    assert (
        origin["binding"]["freeze"] == old_freeze
        and sig["binding"]["roster"] == r.ROSTER
    )
    assert (sig["n"], sig["calls"], sig["timed"], sig["large"]) == (
        5349,
        26745,
        256,
        512,
    )
    assert (
        pooled["bindings"]["freeze"] == shared_freeze
        and pooled["bindings"]["specialist"] == old_result
    )
    book, serial, engine, retained = sig["binding"]["pins"]
    d, t, large, prior = [
        r.read(S / (k + ".json"), v)
        for k, v in zip(
            ("native", "cold-pages", "large", "retain"),
            (book, serial, engine, retained),
            strict=True,
        )
    ]
    assert t["original"] == book and d["binding"]["roster"] == r.ROSTER
    a = attestation["bindings"]
    rendered = r.read(T / "documents.json", a["documents"])
    warm = r.read(T / "warm.json", a["control"])
    assert rendered["bindings"]["prior"] == old_freeze
    assert (
        warm["bindings"]["control"] == engine and warm["bindings"]["roster"] == r.ROSTER
    )
    for path, summary in [(N, d), (N, t), (W / "documents", rendered)]:
        assert summary["complete"]
        for name, digest in summary["files"].items():
            assert Path(name).name == name
            r.confirmed(path / name, digest)
    for path, proof in [
        (N / "grades.jsonl.gz", origin["cases"]),
        (N / "large.jsonl.gz", large["answers"]),
        (W / "control.gz", warm["answers"]),
        (W / "documents/grades.gz", pooled["files"]["documents"]),
    ]:
        r.confirmed(path, proof)
    return origin, pooled, d, t, large, rendered, warm


def scan_selections(inputs, outputs):
    if len(inputs) != len(outputs):
        raise ValueError("Source count")
    for i, (q, a) in enumerate(zip(inputs, outputs, strict=True)):
        assert q["index"] == a["index"] == i and q["id"] == a["id"]
        assert q["page"] == (a["source"] if "source" in a else a["page"])
        if "clean" in a:
            assert a["clean"] == q["clean"] and a["document"] == q["document"]
    return outputs


def checked_shared_scores(inputs, emissions, scores):
    """Bind compact grades to the page on the separately authenticated emission."""
    if not (len(inputs) == len(emissions) == len(scores)):
        raise ValueError("Shared score count")
    for i, (q, e, g) in enumerate(zip(inputs, emissions, scores, strict=True)):
        assert q["index"] == e["index"] == g["index"] == i
        assert q["id"] == e["id"] == g["id"]
        assert q["page"] == e["page"] and q["donor"] == e["donor"]
        assert q["document"] == g["document"] and q["clean"] == g["clean"]
        assert {"routes", "scores"} <= g.keys()
        for key in ("source", "page"):
            if key in g:
                assert g[key] == e["page"]
    return scores


def reconstruct(versions, requests, aliases):
    origin, pooled, d, t, large, rendered, warm = versions
    camera = {
        c["page"]: (c["pixels"], available(c))
        for c in r.lines(N / "camera.jsonl.gz", d["files"]["camera.jsonl.gz"])
    }
    assert len(camera) == 1286

    def source(pins, folder, filename):
        return scan_selections(
            requests, list(r.lines(folder / filename, pins[filename]))
        )

    specialist = source(d["files"], N, "answers.jsonl.gz")
    auto = source(rendered["files"], W / "documents", "answers.gz")
    old = source({"grades.jsonl.gz": origin["cases"]}, N, "grades.jsonl.gz")
    new = checked_shared_scores(
        requests,
        auto,
        list(r.lines(W / "documents/grades.gz", pooled["files"]["documents"])),
    )
    texts = []
    possible = []
    for i, (z, examples) in enumerate(zip(requests, aliases, strict=True)):
        pixels, page = camera[z["page"]]
        assert z["pixels"] == pixels
        a = specialist[i]["outputs"]
        b = auto[i]["outputs"]
        assert set(a) == set(SPECIAL) and set(b) == set(SHARED)
        assert specialist[i]["donor"] == z["donor"] == auto[i]["donor"]
        left = {k: native(a[k]) for k in SPECIAL}
        right = {k: native(b[k]["auto"]) for k in SHARED}
        value = {k: measure(v, examples) for k, v in left.items()}
        assert set(old[i]["scores"]) == set(SPECIAL) | {"reachable"}
        assert all(old[i]["scores"][k] == value[k] for k in value)
        reachable = any(
            0 < len(x) <= 96 and x in page.lower() for x in map(r.normal, examples)
        )
        assert reachable == old[i]["scores"]["reachable"]["exact"]
        assert all(
            not value[k]["exact"] or reachable for k in SPECIAL if k != "exchange"
        )
        possible.append(reachable)
        values = {k: value[k] for k in ("spatial", "original", "flat")}
        for k, entry in b.items():
            values[k] = measure(right[k], examples)
            control = native(entry["prescribed"]) if "prescribed" in entry else right[k]
            values["forced_" + k] = measure(control, examples)
            assert new[i]["routes"][k] == entry["auto"]["camera"]
        assert values == new[i]["scores"]
        right["other"] = right.pop("exchange")
        quotes = {**left, **right}
        assert set(quotes) == set(NAMES)
        texts.append({k: r.normal(v) for k, v in quotes.items()})
    return dict(camera=camera, old=old, new=new, texts=texts, possible=possible)


def clocks(versions, requests, aliases, old, new):
    _, _, _, t, large, rendered, warm = versions
    fresh = list(r.lines(N / "fresh.jsonl.gz", t["files"]["fresh.jsonl.gz"]))
    raw = {
        (x["index"], x["view"]): x
        for x in r.lines(N / "large.jsonl.gz", large["answers"])
    }
    primary = list(r.lines(W / "documents/timing.gz", rendered["files"]["timing.gz"]))
    other = list(r.lines(W / "control.gz", warm["answers"]))
    assert (len(fresh), len(raw), len(primary), len(other)) == (256, 512, 768, 1024)
    n = 0
    drift = 0

    def stopped(y):
        return y["text"] if y["stop"] == "eos" else ""

    for i, q in enumerate(requests):
        if q["timing"] is None:
            assert "timed" not in old[i] and "timed" not in new[i]
            continue
        j = q["timing"]
        assert (
            fresh[j]["timing"] == j
            and fresh[j]["id"] == q["id"]
            and fresh[j]["index"] == i
        )
        refs = aliases[i]
        first = {"fresh": measure(native(fresh[j]["reply"]), refs)}
        for which in ("image", "question"):
            x = raw[i, which]
            assert x["id"] == q["id"] and x["timing"] == j
            first[which] = measure(x["text"], refs)
            first[which + "_stopped"] = measure(stopped(x), refs)
        assert first == old[i]["timed"]
        local = primary[j::256]
        warmup, *base = other[j::256]
        assert warmup["pass"] == 0 and warmup["index"] == i
        for k, (a, b) in enumerate(zip(local, base, strict=True)):
            assert k == a["sweep"] == b["pass"] - 1
            assert (
                a["index"] == b["index"] == i
                and a["timing"] == b["timing"] == new[i]["timing"] == j
            )
        values = {
            "system": [measure(native(x["reply"]), refs) for x in local],
            "image": [measure(x["text"], refs) for x in base],
            "stopped": [measure(stopped(x), refs) for x in base],
        }
        assert values == new[i]["timed"]["individual"]
        merged = {
            k: {m: math.fsum(p[m] for p in seq) / 3 for m in METRICS}
            for k, seq in values.items()
        }
        merged.update(
            first=first["image"],
            first_stopped=first["image_stopped"],
            question=first["question"],
        )
        copy = new[i]["timed"]["values"]
        assert set(copy) == set(merged)
        drift = max(
            drift,
            max(abs(v[m] - copy[k][m]) for k, v in merged.items() for m in METRICS),
        )
        n += 1
    assert n == 256 and drift < 1e-14
    return dict(
        first=n,
        controls=len(raw),
        warm_answers=len(primary) + len(other) - 256,
        max_difference=drift,
    )


def draws(docs, matrix, seed):
    # Accumulate the actual list of rows in each group, in native source order.
    groups = {}
    for i, x in enumerate(docs):
        groups.setdefault(x, []).append(i)
    sums = np.array([matrix[idx].sum(axis=0) for idx in groups.values()])
    weights = np.array([len(idx) for idx in groups.values()])
    n = len(groups)
    rng = np.random.Generator(np.random.PCG64(seed))
    out = np.empty((B, matrix.shape[1]), dtype=float)
    for start in range(0, B, 128):
        a = min(128, B - start)
        idx = rng.integers(0, n, a * n)
        hist = np.bincount(
            idx + np.repeat(np.arange(a) * n, n), minlength=a * n
        ).reshape((a, n))
        out[start : start + a] = (hist @ sums) / (hist @ weights)[:, None]
    return out


def verify_panel(rows, report, old, timed=False):
    if timed:
        if old:
            rows = sorted(rows, key=lambda x: x["timing"])
        cells = [z["timed"] if old else z["timed"]["values"] for z in rows]
    else:
        cells = [z["scores"] for z in rows]
    keys = tuple(cells[0])
    assert all(q.keys() == cells[0].keys() for q in cells)
    slots = [(k, v) for k in keys for v in METRICS]
    arr = np.array([[z[k][v] for k, v in slots] for z in cells], dtype=float)
    observed = arr.mean(0)
    docs = [z["document"] for z in rows]
    assert report["documents"] == len(set(docs))
    assert len(rows) == report["questions" if old else "n"]
    values = draws(docs, arr, 602990 if old else 603172)
    cols = {name + "." + v: t for t, (name, v) in enumerate(slots)}
    if old:
        terms = {
            k + "." + v: (z["means"][v], z["intervals"][v])
            for k, z in report["methods"].items()
            for v in METRICS
        }
        terms.update(
            {
                k + "." + v: (z["delta"][v], z["intervals"][v])
                for k, z in report["changes"].items()
                for v in METRICS
            }
        )
    else:
        terms = {k: (z["mean"], z["interval"]) for k, z in report["measures"].items()}
    assert set(cols) <= set(terms)
    n = 0
    drift = 0.0
    for key, (mean, interval) in terms.items():
        k, m = key.split(".")
        names = k.split("-")
        i = cols[names[0] + "." + m]
        obs, curve = observed[i], values[:, i]
        if len(names) > 1:
            assert len(names) == 2
            j = cols[names[1] + "." + m]
            obs -= observed[j]
            curve = curve - values[:, j]
        delta = float(np.abs(np.quantile(curve, [0.025, 0.975]) - interval).max())
        drift = max(drift, abs(float(obs) - mean), delta)
        n += 1
    if drift > 1.0e-10:
        raise ValueError(("Interval recount", old, timed, drift))
    return dict(
        rows=len(cells), documents=len(set(docs)), intervals=n, max_difference=drift
    )


def paired(addresses, aliases, marks, possible):
    labels = [{v for t in a if (v := r.normal(t))} for a in aliases]
    accepted = [(i, j) for i, j in addresses if labels[i].isdisjoint(labels[j])]
    out = dict(
        enrolled=len(addresses),
        ambiguous=len(addresses) - len(accepted),
        n=len(accepted),
        camera_both=sum(possible[i] and possible[j] for i, j in accepted),
    )
    if not accepted:
        return out
    numbers = {}
    binary = np.zeros((len(accepted), len(NAMES)), dtype=np.int8)
    for col, name in enumerate(NAMES):
        outcomes = Counter()
        for row, (i, j) in enumerate(accepted):
            a, b = marks[i][name], marks[j][name]
            x, y = a in labels[i], b in labels[j]
            outcomes["both"] += int(x and y)
            outcomes["either"] += int(x or y)
            outcomes["one"] += int(x != y)
            outcomes["repeated"] += int(bool(a) and a == b)
            outcomes["transposed"] += int(a in labels[j] and b in labels[i])
            binary[row, col] = int(x and y)
        assert outcomes["both"] + outcomes["one"] == outcomes["either"]
        assert outcomes["both"] + outcomes["repeated"] + outcomes["transposed"] <= len(
            accepted
        )
        numbers[name] = dict(outcomes)
    indices = np.random.Generator(np.random.PCG64(603184)).integers(
        0, len(accepted), size=(B, len(accepted))
    )
    comparisons = {}
    for a, b in PAIRS:
        delta = binary[:, NAMES.index(a)] - binary[:, NAMES.index(b)]
        interval = np.quantile(delta[indices].mean(1), [0.025, 0.975]).tolist()
        comparisons[a + "-" + b] = dict(
            gain=int((delta > 0).sum()),
            loss=int((delta < 0).sum()),
            mean=float(delta.mean()),
            interval=interval,
        )
    out.update(methods=numbers, differences=comparisons)
    return out


def stats(checks, versions):
    evidence = {}
    for key, head, old, names in [
        ("old", versions[0], True, ["all", "disjoint", "controls"]),
        ("new", versions[1]["documents"], False, ["full", "clean", "timed"]),
    ]:
        original = checks[key]
        evidence[key] = {
            name: verify_panel(rows, head[name], old, name == names[-1])
            for name, rows in zip(
                names,
                [
                    original,
                    [x for x in original if x["clean"]],
                    [x for x in original if "timed" in x],
                ],
                strict=True,
            )
        }
    return evidence


def passes(clean, comparisons):
    return clean["n"] >= 64 and all(
        clean["differences"][k]["interval"][0] > 0 for k in comparisons
    )


def main(sources, old_freeze, old_result, shared_freeze, shared_result):
    if not __debug__ or sources != SOURCE_PIN:
        raise ValueError("Need original source digest and assertions")
    if OUT.exists():
        raise FileExistsError(OUT)
    start = perf_counter()
    os.umask(0o077)
    from research.glyph_law.inputs import bounds

    cg = bounds(8, False)
    rows, indices, projected = r.selection()
    if r.read(r.SELECTION, sources) != projected:
        raise ValueError("Source selection changed")
    versions = check_release(old_freeze, old_result, shared_freeze, shared_result)
    aliases = references(rows)
    checks = reconstruct(versions, rows, aliases)
    cost = clocks(versions, rows, aliases, checks["old"], checks["new"])
    print("Validated", len(rows), "rows", flush=True)
    groups = {
        k: paired(seq, aliases, checks["texts"], checks["possible"])
        for k, seq in indices.items()
    }
    figures = stats(checks, versions)
    decisions = dict(
        transfer=passes(groups["clean"], ["aligned-next", "aligned-direct"]),
        layout=passes(groups["clean"], ["spatial-flat"]),
    )
    seconds = perf_counter() - start
    assert seconds < 5400 and int((cg / "memory.swap.current").read_text()) == 0
    result = dict(
        sources=sources,
        score_source=r.digest(Path(__file__)),
        freeze=old_freeze,
        result=old_result,
        shared_freeze=shared_freeze,
        shared_result=shared_result,
        rows=len(rows),
        images=len(checks["camera"]),
        answers=len(rows) * len(NAMES),
        verified=True,
        timed=cost,
        interval_check=figures,
        decision=decisions,
        groups=groups,
        seed=603184,
        draws=B,
        seconds=seconds,
        peak=int((cg / "memory.peak").read_text()),
    )
    print("Decisions", decisions, flush=True)
    r.write(OUT, result)


if __name__ == "__main__":
    main(*sys.argv[1:])
