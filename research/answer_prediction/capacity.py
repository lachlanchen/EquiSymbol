"""Which answers are impossible to select by changing the two directions alone?

The exclusion certificate uses *integers* on the exact binary32 coefficients.
Search and the separate labelled-key diagnostic use double precision.
"""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from itertools import islice
from math import ldexp
import sys
from time import perf_counter

import numpy as np
import torch

from equisymbol.answer_prediction import parts, pictures
from radial.stream_image_pointer import INTERVAL
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from . import train, emit, verify, grade


PROTOCOL = "62cc2635f57cf626ae294ead8ed82d26716523e0e4c506ed02cd540e05678391"
PUBLIC = train.PUBLIC / "capacity"
PRIVATE = train.PRIVATE / "capacity"
OUT = PUBLIC / "result.json"
W = INTERVAL


def scaled(x):
    # A finite binary32 coefficient is an integer divided by 2^149.
    return int(ldexp(float(x), 149))


def certificate(base, keys, gold, weights):
    """Prove sum w (B_r-B_g) > 4 (||sum w a|| + ||sum w b||) by squaring twice."""
    if base.dtype != np.float32 or keys.dtype != np.float32 or not weights:
        raise ValueError("Use fitted binary32 coefficients and a nonempty mixture")
    if not 0 <= gold < len(base) or not np.isfinite(base[gold]):
        raise ValueError("Invalid gold interval")
    total = 0
    vectors = [[0] * keys.shape[2] for _ in range(2)]
    g, d = divmod(gold, W)
    for k, c in weights.items():
        if not isinstance(c, int) or c <= 0 or not 0 <= k < len(base) or not np.isfinite(base[k]):
            raise ValueError("Invalid witness")
        total += c * (scaled(base[k]) - scaled(base[gold]))
        left, step = divmod(k, W)
        for role, (i, j) in enumerate(((g, left), (g + d, left + step))):
            for pos, (target, other) in enumerate(zip(keys[i, role], keys[j, role], strict=True)):
                vectors[role][pos] += c * (scaled(target) - scaled(other))
    a, b = (sum(v * v for v in x) for x in vectors)
    slack = total * total - 16 * (a + b)
    return bool(total > 0 and slack > 0 and slack * slack > 1024 * a * b)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class Field:
    def __init__(self, base, keys):
        assert base.shape == (len(keys) * W,) and keys.ndim == 3 and keys.shape[1] == 2
        self.base = base
        self.keys = keys
        self.k = keys.astype(np.float64)
        self.legal = np.flatnonzero(np.isfinite(base))
        self.a, d = divmod(self.legal, W)
        self.b = self.a + d
        assert (self.b < len(keys)).all()
        self.scores = base[self.legal].astype(np.float64)
        self.starts = self.k[:, 0]
        self.ends = self.k[:, 1]

    def origins(self, gold):
        start, d = divmod(gold, W)
        return self.starts[start], self.ends[start + d]

    def advantage(self, gold, start, end):
        """All rivals' score differences from the proposed answer."""
        x, y = self.origins(gold)
        left = 4 * ((self.starts - x) @ start)
        right = 4 * ((self.ends - y) @ end)
        return self.scores - float(self.base[gold]) + left[self.a] + right[self.b]

    def check(self, gold):
        x, y = self.origins(gold)
        ideal = self.advantage(gold, unit(x), unit(y))
        ideal[self.legal == gold] = -np.inf
        deficit = float(np.max(ideal))
        if deficit < -1e-7:
            return dict(
                pos=gold,
                ideal=True,
                excluded=False,
                margin=None if not np.isfinite(deficit) else -deficit,
            )

        def success(weights):
            assert certificate(self.base, self.keys, gold, weights)
            return dict(
                pos=gold,
                ideal=False,
                excluded=True,
                witness=[[int(pos), int(count)] for pos, count in sorted(weights.items())],
            )

        # The closest rival after discounting the entire achievable swing.
        radius = 4 * (
            np.linalg.norm(self.starts - x, axis=1)[self.a]
            + np.linalg.norm(self.ends - y, axis=1)[self.b]
        )
        gap = self.scores - float(self.base[gold]) - radius
        gap[self.legal == gold] = -np.inf
        at = int(np.argmax(gap))
        if gap[at] > 0 and certificate(self.base, self.keys, gold, {int(self.legal[at]): 1}):
            return success({int(self.legal[at]): 1})
        # A high-scoring collection of opposing keys can be a stronger witness.
        k = min(16, len(ideal) - 1)
        top = np.argpartition(-self.scores, k)[: k + 1]
        best = sorted(
            (int(self.legal[i]) for i in top if self.legal[i] != gold),
            key=lambda j: (-float(self.base[j]), j),
        )
        for n in (2, 4, 8, 16):
            if len(best) >= n:
                w = {j: 1 for j in best[:n]}
                if certificate(self.base, self.keys, gold, w):
                    return success(w)
        # Optimize a lower bound on the best rival by conditional gradients.
        # At each step choose an interval, accumulate integer weights and use
        # only the original exact predicate to issue a positive certificate.
        weights = Counter()
        u = np.zeros_like(x)
        v = np.zeros_like(y)
        z = 0.0
        for step in range(1, 65):
            i = int(self.legal[at])
            r, t = self.origins(i)
            weights[i] += step
            u += step * (x - r)
            v += step * (y - t)
            z += step * (float(self.base[i]) - float(self.base[gold]))
            if z > 4 * (np.linalg.norm(u) + np.linalg.norm(v)) and certificate(
                self.base, self.keys, gold, weights
            ):
                return success(weights)
            gaps = self.advantage(gold, unit(u), unit(v))
            gaps[self.legal == gold] = -np.inf
            at = int(np.argmax(gaps))
            if gaps[at] < -1e-7:
                return dict(pos=gold, ideal=False, excluded=False, search_solution=True)
        return dict(pos=gold, ideal=False, excluded=False, search_solution=False)


def judge(base, keys, golds, winner):
    field = Field(base, keys)
    rows = [field.check(i) for i in golds]
    won = winner in golds
    possible = any(r["ideal"] for r in rows)
    impossible = all(r["excluded"] for r in rows)
    individual = all(len(r.get("witness", [])) == 1 for r in rows)
    assert rows and not (won and impossible)
    return dict(
        correct=won,
        ideal=possible,
        ideal_recovers=possible and not won,
        correct_without_ideal=won and not possible,
        excluded=impossible,
        single=individual,
        mixture_only=impossible and not individual,
        numerical_solution=not (won or possible) and any(r.get("search_solution", False) for r in rows),
        unresolved=not (
            won or possible or impossible or any(r.get("search_solution", False) for r in rows)
        ),
        occurrences=rows,
    )


def partition(rec):
    return "/".join((rec["section"], rec["view"], rec["language"]))


def extract(raw, n, m):
    return raw[n * W : (n + m) * W].astype("<f4", copy=False)


def independent_recount(folder, h):
    """Check witnesses from saved fields and the original authenticated logits."""
    counts = {p: Counter() for p in grade.MAIN}
    worst = Counter()
    with (emit.DEST / "predict-without.logits").open("rb") as base, (folder / "keys.bin").open(
        "rb"
    ) as f:
        for row in load_rows(folder / "cases.gz", h):
            size = row["cells"]
            raw = f.read(size * 2 * 32 * 4)
            assert sha256(raw).hexdigest() == row["key_hash"]
            keys = np.frombuffer(raw, dtype="<f4").reshape(size, 2, 32)
            base.seek(row["offset"])
            logits = base.read(size * W * 4)
            assert sha256(logits).hexdigest() == row["base_hash"]
            b = np.frombuffer(logits, dtype="<f4")
            main = row["panel"]
            counter = counts[main]
            stats = row["status"]
            sites = set()
            exclude = []
            single = []
            for answer in stats["occurrences"]:
                i = answer["pos"]
                assert i not in sites and np.isfinite(b[i])
                sites.add(i)
                w = dict(answer.get("witness", []))
                assert bool(w) == answer["excluded"]
                exclude.append(bool(w))
                single.append(len(w) == 1)
                if w:
                    assert certificate(b, keys, i, w)
                    worst[main] = max(worst[main], len(w))
            assert all(exclude) == stats["excluded"] and all(single) == stats["single"]
            assert (row["chosen"] in sites) == stats["correct"]
            counter.update(
                cases=1, accepted_sites=len(sites), witnesses=sum(exclude), single_sites=sum(single)
            )
            for k, v in stats.items():
                if isinstance(v, bool):
                    counter[k] += int(v)
        assert not f.read(1)
    for k, n in zip(grade.MAIN, (498, 705, 606), strict=True):
        result = counts[k]
        assert (
            result["cases"]
            == n
            == sum(
                result[name]
                for name in ("correct", "excluded", "ideal_recovers", "numerical_solution", "unresolved")
            )
        )
        assert result["single"] + result["mixture_only"] == result["excluded"]
        result["largest_witness"] = worst[k]
    return counts


@torch.inference_mode()
def replay(folder, reader, data, grades, labels):
    names = ("predict", "predict-without")
    records = []
    same = 0
    drift = 0.0
    largest = 0.0
    order = iter(zip(data, grades, emit.prior.requests(), strict=True))
    with ExitStack() as stack:
        handles = {k: stack.enter_context((emit.DEST / (k + ".logits")).open("rb")) for k in names}
        out = stack.enter_context((folder / "keys.bin").open("xb"))
        while bundle := list(islice(order, emit.prior.BATCH)):
            active = any(partition(g) in grade.MAIN for _, g, _ in bundle)
            if active:
                pairs = [(q, p) for _, _, (_, q, p) in bundle]
                obs = emit.prior.erase(reader.observe(pairs), [r for r, _, _ in bundle])
                on, pred = reader.layer.fields(obs.page, obs.bank)
                with emit.omit(reader.layer):
                    off = reader.layer(obs.page, obs.bank)
                _, keys = reader.layer.local(pictures(obs.page, obs.bank), *parts(obs.page))
                assert keys.dtype == torch.float32 and torch.isfinite(keys).all()
                keys = keys.cpu().numpy()
                pred = pred.cpu().numpy()
                largest = max(largest, float(np.linalg.norm(pred.astype(np.float64), axis=-1).max()))
                full = dict(zip(names, (on.cpu().numpy(), off.cpu().numpy()), strict=True))
            for row, (r, g, (s, q, p)) in enumerate(bundle):
                assert all(s[k] == r[k] == g[k] for k in s)
                assert [len(q), len(p)] == r["sizes"]
                offset = handles["predict-without"].tell()
                values = {}
                for name, file in handles.items():
                    raw = file.read(len(p) * W * 4)
                    assert sha256(raw).hexdigest() == r["scores"][name]
                    if active:
                        assert raw == extract(full[name][row], len(q), len(p)).tobytes()
                        values[name] = np.frombuffer(raw, dtype="<f4")
                key = partition(g)
                if key not in grade.MAIN:
                    continue
                _, spans = grade.previous.entry(r, p, labels)
                gold = sorted(
                    {a * W + (b - a - 1) for a, b in spans if 0 <= a < b <= len(p) and b - a <= W}
                )
                memory = keys[row, len(q) : len(q) + len(p)]
                b = values["predict-without"]
                legal = np.flatnonzero(np.isfinite(b))
                left, d = divmod(legal, W)
                plus = 4 * (memory.astype(np.float64) * pred[row]).sum(-1)
                observed = values["predict"][legal].astype(np.float64)
                expected = b[legal].astype(np.float64) + plus[left, 0] + plus[left + d, 1]
                drift = max(drift, float(np.abs(observed - expected).max()))
                same += len(legal)
                winner = int(values["predict"].argmax())
                chosen = g["arms"]["predict"]
                assert divmod(winner, W) == (chosen["left"], chosen["right"] - chosen["left"] - 1)
                report = judge(b, memory, gold, winner)
                assert report["correct"] == chosen["exact"]
                packet = memory.astype("<f4", copy=False).tobytes()
                out.write(packet)
                records.append(
                    dict(
                        panel=key,
                        uid=r["uid"],
                        offset=offset,
                        cells=len(p),
                        base_hash=r["scores"]["predict-without"],
                        key_hash=sha256(packet).hexdigest(),
                        chosen=winner,
                        status=report,
                    )
                )
        assert not any(file.read(1) for file in handles.values())
    assert drift < 1e-4 and largest < 1 + 1e-5
    h = save_rows(folder / "cases.gz", records)
    counts = independent_recount(folder, h)
    return dict(
        panels=counts,
        legal_intervals=same,
        max_shift_drift=drift,
        max_direction_norm=largest,
        cases=h,
        keys=sha(folder / "keys.bin"),
    )


def main(pin):
    from tempfile import TemporaryDirectory
    from pathlib import Path

    t = perf_counter()
    if not __debug__ or sha(grade.RESULT) != pin or sha(PUBLIC / "protocol.md") != PROTOCOL:
        raise ValueError("Need the authenticated grading result and prior specification")
    if PRIVATE.exists() or OUT.exists():
        raise FileExistsError(OUT)
    train.bounds(20, True)
    emit.prior.base.previous.fit.data.lens.numerical()
    src = sha(__file__)
    doc = read(grade.RESULT)
    assert doc["code"] == grade.code()
    spec, rows = verify.checked(doc["answers"], doc["proof"])
    b = spec["bindings"]
    grades = load_rows(grade.LEDGER, doc["ledger"])
    labels = grade.previous.labels(read(emit.prior.FREEZE))
    with train.job(0.64) as run, TemporaryDirectory(dir=train.PRIVATE) as tmp:
        assert run.world == 1
        before = train.energy(run.gpus)
        reader = train.restore("predict", b["terminals"]["predict"], b["trial"], run.device)
        folder = Path(tmp)
        results = replay(folder, reader, rows, grades, labels)
        assert sha(__file__) == src and sha(grade.RESULT) == pin
        for k, counts in results["panels"].items():
            assert doc["panels"][k]["scores"]["predict"]["correct"] == counts["correct"]
        results.update(
            grades=pin,
            protocol=PROTOCOL,
            implementation=src,
            cost=train.guard(t),
            board=[before, train.energy(run.gpus)],
        )
        assert results["cost"]["wall_seconds"] < 3600
        folder.rename(PRIVATE)
        write(OUT, results)
        print(sha(OUT), results["panels"], results["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
