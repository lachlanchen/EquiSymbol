"""Reconstruct the ordered digits and physical source of every scalar prompt before scoring."""

from time import perf_counter
from zipfile import ZipFile
import sys
import numpy as np

from radial.stream_selection_base import lexicon
from research import verify_stream_reading_transfer as original
from research import emit_stream_scalar_cuts as generated
from research import measure_stream_scalar_cuts as dev
from research import check_stream_expansion as contrast
from research.check_stream_scalar import inputs, letter, decode, HERE as PRIOR
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import write, sha, read

HERE = "research/check_stream_scalar_cuts.py"
OUT = generated.fit.PUBLIC / "confirmation.json"


def development(meta, codec):
    gold = read(dev.OUT)
    assert meta["dev"] == sha(dev.OUT)
    src = dev.direct
    archives = dev.REPLIES
    active = np.fromfile(archives / "visible.bool", dtype=bool)
    top = np.fromfile(archives / "digits.u8", dtype=np.uint8).reshape(-1, 3)
    counts = np.fromfile(archives / "logp.f32", dtype="<f4")
    assert len(top) == len(active) == len(counts) and np.isfinite(counts).all()
    idx = np.fromfile(dev.fit.FILES / "dev.u16", dtype="<u2")
    alphabet = (dev.fit.FILES / "alphabet.txt").read_text()
    rows = np.load(dev.fit.FILES / "dev.npy", allow_pickle=False)
    target = np.fromfile(src.TABLE / "dev.u16", dtype="<u2").reshape(-1, 4)
    direct = np.fromfile(src.OUTPUT / "tied.u16", dtype="<u2").reshape(-1, 4)
    with np.load(dev.old.COSTS, allow_pickle=False) as f:
        old = f["field_pred"]
    assert np.array_equal(old != dev.old.UNK, active)
    known = idx != 65535
    visible = np.zeros(len(top), bool)
    label = []
    raw = {k: [] for k in ("field", "tied", "scalar", "initial")}
    initial = generated.control.dev
    parent = read(initial.OUT)
    assert sha(initial.OUT) == read(generated.control.FROZEN)["dev"]
    assert sha(initial.REPLIES / "digits.u8") == parent["files"]["digits.u8"]
    old_prediction = np.fromfile(initial.REPLIES / "digits.u8", dtype="u1").reshape(-1, 3)
    misses = {k: 0 for k in raw}
    correct = {k: 0 for k in raw}
    for k, w in zip(rows["offset"].tolist(), rows["n"].tolist(), strict=True):
        cur = slice(k, k + w)
        ids = target[cur]
        ref = ids[ids > 0].tolist()
        t = decode(codec, ref)
        truth = t.decode()
        assert len(truth) == w
        label.append(truth)
        oldtext = "".join(alphabet[int(v)] if v != 65535 else chr(65533) for v in old[cur])
        hyp = "".join(map(letter, top[cur]))
        oldhyp = "".join(map(letter, old_prediction[cur]))
        visible[cur] = [x == y for x, y in zip(hyp, truth, strict=True)]
        claim = direct[cur]
        for method, text, actions in (
            ("field", oldtext.encode(), [z + 1 for z in codec.encode(oldtext)]),
            ("scalar", hyp.encode(), [z + 1 for z in codec.encode(hyp)]),
            ("initial", oldhyp.encode(), [z + 1 for z in codec.encode(oldhyp)]),
            ("tied", None, claim[claim > 0].tolist()),
        ):
            c = claim if method == "tied" else None
            if c is not None:
                text = decode(codec, actions)
            hits = (
                visible[cur]
                if method == "scalar"
                else np.asarray([p == q for p, q in zip(oldhyp, truth, strict=True)])
                if method == "initial"
                else (old[cur] == idx[cur]) & active[cur]
                if method == "field"
                else (claim == ids).all(1)
            )
            eligible = known[cur]
            raw[method].append(
                (
                    int((eligible & hits).sum()),
                    int(eligible.sum()),
                    int(ref == actions),
                    1,
                    contrast.distance(ref, actions),
                    len(ref),
                )
            )
            correct[method] += int(text == t)
            misses[method] += contrast.distance(t, text)
    for name in raw:
        g = gold["pieces"][name] if name != "initial" else parent["pieces"]["scalar"]
        val = np.asarray(raw[name])
        assert (correct[name], misses[name]) == (g["equal"], g["byte_edit"])
        assert tuple(val[:, 2:].sum(axis=0).tolist()) == (
            g["same_tokens"],
            g["pieces"],
            g["edit"],
            g["addresses"],
        )
    actual = np.frombuffer("".join(label).encode("utf-32le"), dtype="<u4")
    abc = np.fromiter(map(ord, alphabet), np.int32)
    assert (abc[idx[known]] == actual[known]).all() and not np.isin(actual[~known], abc).any()
    for name, mask in (
        ("covered", known),
        ("visible", active),
        ("missing", ~known),
        ("unpainted", known & ~active),
    ):
        assert gold["groups"][name]["scalar"] == dict(n=int(mask.sum()), exact=int(visible[mask].sum()))
    assert int(((old == idx) & active).sum()) == gold["groups"]["all"]["field"]["exact"]
    # The recount uses the previous comparison's 10,000 paired family draws.
    values = {("ordinary" if k == "field" else k): np.asarray(v) for k, v in raw.items()}
    report = contrast.paired(rows["family"], values)
    other = contrast.paired(rows["family"], {"ordinary": values["initial"], "scalar": values["scalar"]})
    report["versus_initial"] = other["versus_ordinary"]
    report["means"]["field"] = report["means"].pop("ordinary")
    report["versus_field"] = report.pop("versus_ordinary")
    return report


def main(pin):
    t = perf_counter()
    root = cpu()
    if OUT.exists():
        raise FileExistsError("Preserve the first verification")
    m, src, cases, out, slots = generated.verify(pin)
    codec, joint = lexicon()
    family = development(m, codec)
    print("paired", family, flush=True)
    pages = generated.prev.inputs.load_ink(joint, src)
    required = inputs(codec, cases, slots, pages, src)
    unique = set()
    cells = 0
    with ZipFile(generated.RELEASE / "pixels.zip") as bank:
        for r in out:
            cells += original.check_reply(
                bank, joint.alphabet, joint, r | dict(prompt=required.pop(r["key"]))
            )
            unique.add(r["wire"])
        assert not required and sorted(bank.namelist()) == sorted(unique)
    write(
        OUT,
        dict(
            script=sha(HERE),
            prior=sha(PRIOR),
            direct=sha(contrast.HERE),
            freeze=pin,
            fields=len(pages),
            requests=len(cases),
            replies=len(out),
            cells=cells,
            unique=len(unique),
            development=family,
            cost=receipt(root, t),
        ),
    )
    print(sha(OUT), len(out), cells, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
