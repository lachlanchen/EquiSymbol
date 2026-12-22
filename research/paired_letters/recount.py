"""Independent four-cell and group reduction of the completed releases."""

from zipfile import ZipFile
import sys
import numpy as np
from research.writing_phrases import recount as old, free as previous
from . import study as s, result, free, choices


def sheet(report, split, f, bank, keys, seed):
    name = previous.name(split, f)

    def extract(where, field):
        with np.load(where / name, allow_pickle=False) as z:
            return z[field]

    def both(field):
        return np.hstack(
            (extract(free.ROOT, field), extract(previous.ROOT, field)[:, [1, 3, 0]])
        )

    shown = both("pixels")
    text = both("spelling")
    u = extract(choices.ROOT, "scores")
    v = extract(old.opt.ROOT, "scores")
    costs = np.concatenate([u, v[:, [1, 3, 0]]], 1)
    picked = costs.argmax(2)
    scores = costs[
        np.arange(len(keys))[:, None],
        np.arange(len(result.ARMS)),
        np.array(keys)[:, None],
    ]
    good = picked == np.array(keys)[:, None]
    sizes = bank["sizes"]
    groups = np.array([j for j, n in enumerate(sizes) for _ in range(n)])
    assert len(shown) == len(keys) == len(groups) == report["n"]
    fresh = ~bank["matches"].any((0, 1, 3))
    clean = np.repeat([all(t) for t in np.split(fresh, np.cumsum(sizes)[:-1])], sizes)
    assert clean.sum() == report["clean"]
    face = s.FACES[f]
    expected = bank["address_" + face][groups, keys]
    spellings = bank["phrases"][groups, keys]
    matches = text == spellings[:, None]
    count = np.empty_like(picked, dtype=np.int16)
    with ZipFile(previous.held.FIELDS / (face + ".zip")) as src, ZipFile(
        free.ROOT / "ink.zip"
    ) as answers, ZipFile(previous.ROOT / "ink.zip") as earlier:
        given, out, control = (old.reader(z) for z in (src, answers, earlier))
        for k, (tgt, items) in enumerate(
            zip(expected.tolist(), shown.tolist(), strict=True)
        ):
            g = given(tgt)
            for j, v in enumerate(items):
                r = out(v) if j < 9 else control(v)
                count[k, j] = sum(1 for a, b in zip(g, r, strict=True) if a == b)
    exact = count == 4
    assert (exact == (shown == expected[:, None])).all()
    result_checks = {}
    for j, label in enumerate(result.ARMS):
        row = report["methods"][label]
        assert count[:, j].sum() == row["letters"] and exact[:, j].sum() == row["hits"]
        assert (
            matches[:, j].sum() == row["spellings"]
            and good[:, j].sum() == row["choices"]
        )
        assert (
            exact[clean, j].sum() == row["clean_hits"]
            and good[clean, j].sum() == row["clean_choices"]
        )
        assert (
            np.logical_and.reduceat(exact[:, j], np.r_[0, sizes.cumsum()[:-1]]).sum()
            == row["free_groups"]
        )
        assert (
            np.logical_and.reduceat(good[:, j], np.r_[0, sizes.cumsum()[:-1]]).sum()
            == row["choice_groups"]
        )
    for tag, values in report["contrasts"].items():
        i, j = map(result.ARMS.index, tag.split("-"))
        for suffix, arr in (("", exact), ("/choices", good), ("/letters", count / 4.0)):
            dif = arr[:, i].astype(float) - arr[:, j]
            result_checks[tag + suffix] = dif
            if suffix != "/letters":
                comp = values["choice" if suffix else "free"]
                assert (dif > 0).sum() == comp["gains"] and (dif < 0).sum() == comp[
                    "losses"
                ]
    drift = old.bootstrap(sizes, result_checks, report["limits"], seed)
    errors = []
    for tag, left, right, mid in (("updated", 4, 5, 2), ("old", 7, 8, 6)):
        values = report["geometry"][tag]
        active = np.isfinite(scores[:, mid])
        assert active.sum() == report["geometry"]["supported"]
        a, b, r = [scores[active, k] for k in (left, right, mid)]
        delta = (r - a) * 0.5 + (r - b) * 0.5
        for x, y in [
            (a, "same_nats"),
            (b, "other_nats"),
            (r, "compiled_nats"),
            (-delta, "mean_saving"),
        ]:
            errors.append(abs(float(-x.mean()) - values[y]))
    assert max(errors) < 1e-10
    return dict(
        outputs=shown.size,
        choice_scores=costs.size,
        cells=count.size * 4,
        limits=len(result_checks),
        interval_drift=drift,
        log_drift=max(errors),
    ), (text, picked)


def decide(rows, params):
    def hit(name, floor, f=None):
        return all(
            v["limits"][name][1] > floor
            for k, v in rows.items()
            if not f or k.endswith(f)
        )

    base = hit("binding-base", 0, "sans") and hit("binding-base", -0.01, "serif")
    learned = base and hit("binding-post", 0, "sans")
    cost = (
        hit("binding-table", -0.02)
        and hit("binding-old_table", -0.02)
        and params["table"] > params["binding"]
    )
    better = hit("mixture-old_mixture", 0, "sans") and hit(
        "mixture-old_mixture", -0.01, "serif"
    )
    update = better and all(
        r["methods"]["mixture"]["letters"] >= r["methods"]["old_mixture"]["letters"]
        and r["limits"]["mixture-old_mixture/choices"][1] >= -0.01
        for r in rows.values()
    )
    return dict(
        primary=base,
        learned=learned,
        parameters=cost,
        deployment=update,
        offer=base and cost and update,
    )


def main(pin):
    t = s.begin("recount")
    report, b = s.read("result", pin)
    prior, (_, meta, _, auth), _ = result.targets(report["seal"])
    assert prior.items() <= b.items()
    b |= s.bind(s.R / "recount.py", s.previous.D / "recount.py")
    checked = {}
    for split, seed in zip(s.SPLITS, (1200451, 1200452), strict=True):
        bank = previous.held.dataset(meta, split)
        keys = old.codes(split, bank, auth)
        forms = []
        for f, face in enumerate(s.FACES):
            k = split + "_" + face
            checked[k], outputs = sheet(report["tables"][k], split, f, bank, keys, seed)
            forms.append(outputs)
            print(k, checked[k], flush=True)
        same = np.logical_and.reduce(bank["x"][0] == bank["x"][1], axis=1)
        for tag, mask in [
            ("all", np.ones_like(same)),
            ("same_window", same),
            ("different", ~same),
        ]:
            r = report["agreements"][split][tag]
            for idx, k in enumerate(("spellings", "choices")):
                match = [
                    int(np.sum(forms[0][idx][mask, j] == forms[1][idx][mask, j]))
                    for j in range(len(result.ARMS))
                ]
                assert r[k] == dict(zip(result.ARMS, match, strict=True))
    gates = decide(report["tables"], report["parameters"])
    assert report["gates"] == gates
    s.save("recount", t, b, result=pin, replay=checked, gates=gates)


if __name__ == "__main__":
    main(*sys.argv[1:])
