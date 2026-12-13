"""Independent family and visual replay of the dual-question comparison. CPU only."""

from collections import defaultdict
from hashlib import sha256
from time import perf_counter
import sys
import unicodedata as ud

import numpy as np

from research import audit_stream_dialogue as audit
from research import emit_stream_excerpts as native
from research import stream_excerpt_sources as sheets
from research import stream_excerpt_panel as main
from research import stream_excerpt_controls as aux
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import read, write, sha

RESULT = main.OUT / "result.json"
VERIFIED = main.OUT / "recount.json"
LOCAL = main.HERE / "graded"
WHICH = ("prior", "continued")
TONGUES = ("en", "zh")
GRADED = (
    "research/grade_stream_excerpts.py",
    "research/stream_excerpt_replay.py",
    "research/audit_stream_dialogue.py",
)


def norm(s, mode="NFC"):
    return " ".join(ud.normalize(mode, s).casefold().split())


def tapes(path, verify, ask, dat, joint):
    visits, more, output, covers = dat
    requests, roster, pages, prompts = ask
    folder = native.locations(path)[1]
    illustrations = []
    for j, p in enumerate(pages + covers):
        packet = sheets.reopen(joint, sheets.FOLDER if j < len(pages) else folder, p["sha"])
        keep = {}
        for g in packet.cells:
            if g.text is None:
                key = (g.width, g.height, g.rgba)
                keep.setdefault(key, g)
        bank = list(keep.values())
        assert [g.digest for g in bank] == p["bank"]
        illustrations.append(bank)
    audit_rows = iter(load_rows(LOCAL / (path + ".jsonl.gz"), verify["ledger"]))

    def decode(actions, objects, i, mode):
        r = next(audit_rows)
        assert r["phase"] == mode and r["id"] == actions["id"] == i
        cells = audit.reconstruct(actions, "native", joint, objects)
        assert all(cells[k] == r[k] for k in cells)
        return cells

    titles = []
    solved = {}
    all_outputs = {}
    stack, library = sheets.openbooks()
    with stack:
        for j, (q, z) in enumerate(zip(requests, visits, strict=True)):
            call = decode(z["call"], [], j, "title")
            selected = call["raw"] if call["stop"] == "eos" else None
            doc = roster[q["article"]]
            obj = library[doc["repository"]].lookup(selected)
            actual = sha256(obj.text().encode()).hexdigest() if obj else None
            assert actual == z["record"] and z["equivalent"] == (doc["record"] == actual)
            titles.append(dict(key=selected, record=actual))
    for k, (request, item) in enumerate(zip(prompts + more, output, strict=True)):
        surface = decode(item, illustrations[request["article"]], k, "reply")
        tag = (request["index"], request["view"])
        assert tag not in solved
        solved[tag] = k
        all_outputs[k] = surface
    assert next(audit_rows, None) is None
    for i, title in enumerate(titles):
        if title["record"] == roster[requests[i]["article"]]["record"]:
            assert (i, "consult") not in solved
            solved[i, "consult"] = solved[i, "given"]
    return titles, solved, all_outputs


def checked_labels():
    for f, k, g in (
        (main.REPORT, "protected", main.ANSWER),
        (aux.REPORT, "references", aux.KEY),
        (main.previous.REPORT, "protected", main.previous.KEY),
    ):
        assert read(f)[k] == sha(g)
    primary = read(main.ANSWER)
    dictionary = read(aux.KEY)
    order = read(main.previous.KEY)
    sources = audit.catalog(order)
    assert len(primary) == 320 and len(order) == 256 and len(dictionary) == 192
    return primary, dictionary, order, sources


def inspect(row, rep, answer, labels):
    primary, values, order, facts = labels
    i = row["question"]
    j = row["family"]
    t = row["task"]
    z = row["language"]
    view = row["selection"]
    data = row["cohort"]
    trace = rep if view == "consult" else None
    entry = view != "donor"
    if data == "order":
        assert i == 1664 + 4 * j + 2 * z + t
        ref = order[j]
        g = audit.grade(dict(arm="native", layout="intact", reverse=t), answer, ref, trace, facts[j])
        out = dict(
            main=g["main"],
            cited=g["full_statement"],
            entry=g["entry"],
            images=g["pictures"],
            named=g["language"],
            valid=g["valid"],
            eos=g["ended"],
            clip=not g["ended"],
        )
    else:
        text = answer["raw"] or ""
        ink = answer["images"]
        done = answer["stop"] == "eos"
        good = answer["valid"]
        ref = primary[j] if data == "history" else values[j]
        if trace is not None:
            entry = trace["record"] == ref["record"]
        out = dict(entry=entry, clip=not done, valid=good, eos=done)
        if data == "history":
            assert i == 4 * j + 2 * z + t and row["clipped"] == ref["clipped"]
            assert row["prior"] == ref["prior"] and row["pictures"] == len(ref["pictures"])
            first = text.splitlines()[0] if text.splitlines() else ""
            head = ref["head"] in first
            need = audit.ROMAN.findall(norm(ref["tone"]["body"]))
            have = audit.ROMAN.findall(norm(first))
            tone = bool(need) and any(
                have[k - len(need) : k] == need for k in range(len(need), len(have) + 1)
            )
            spoken = good and done and tone and head
            valid_art = ink == ref["pictures"] and audit.BAD.search(text) is None
            options = [ref["meaning"], ref["origin"]]
            gold = [norm(p["body"]) + " [" + str(p["section"]) + "]" for p in options]
            hit = [s in norm(text) for s in gold]
            clear = good and done and hit[t] and sum(hit) == 1
            complete = clear and spoken and valid_art
            out.update(
                head=head,
                tone=tone,
                named=spoken,
                images=bool(ink),
                pictures=valid_art,
                requested=hit[t],
                other=hit[1 - t],
                both=all(hit),
                other_only=hit[1 - t] and not hit[t],
                excerpt=norm(options[t]["body"]) in norm(text),
                only=clear,
                words=entry and clear,
                no_pictures=entry and clear and spoken,
                timeline=entry and spoken and valid_art,
                full=complete,
                main=complete and entry,
            )
        else:
            assert i == 1280 + 2 * j + t and ref["part"] == data and ref["group"] == row["collection"]
            wanted = norm(ref["values"][t], "NFKC")
            other = norm(ref["values"][1 - t], "NFKC")
            reply = norm(text, "NFKC") if done and good else ""
            out.update(
                value=wanted == reply,
                other=reply == other,
                contains=entry and wanted in reply,
                main=entry and reply == wanted,
            )
    if trace is not None:
        out["title"] = trace["key"] == ref["head"]
    assert out == row["grade"]
    return out


def check(all_rows, metrics):
    """Recompute the paired outcomes using keyed dictionaries and order statistics."""
    checks = 0
    intervals = 0
    pass_flags = []

    def verify(a, b, est):
        nonlocal intervals
        assert set(a) == set(b)
        x = np.array([int(a[k]) - int(b[k]) for k in sorted(a)])
        n = len(a)
        assert (sum(a.values()) / n, sum(b.values()) / n) == (est["left"], est["right"])
        assert int((x > 0).sum()) == est["positive"] and int((x < 0).sum()) == est["negative"]
        assert x.mean() == est["delta"]
        rng = np.random.default_rng(848103)
        y = np.sort(np.take(x, rng.integers(n, size=(10_000, n))).sum(axis=1)) / n
        lo = 0.025 * y[249] + 0.975 * y[250]
        hi = 0.975 * y[9749] + 0.025 * y[9750]
        assert max(abs(lo - est["interval"][0]), abs(hi - est["interval"][1])) < 1e-12
        intervals += 1
        return lo

    for part, info in metrics.items():
        roster = [r for r in all_rows if r["cohort"] == part]
        series = [("all", info, roster)]
        for k, sub in info.get("slices", {}).items():

            def which(r):
                return dict(
                    cut=r["clipped"],
                    complete=not r["clipped"],
                    old=r["prior"],
                    new=not r["prior"],
                    one=r["pictures"] == 1,
                    many=r["pictures"] > 1,
                )[k]

            series.append((k, sub, [r for r in roster if which(r)]))
        for k, sub in info.get("collections", {}).items():
            series.append((k, sub, [r for r in roster if r["collection"] == k]))
        for subset, table, rows in series:
            pairs = defaultdict(lambda: defaultdict(list))
            hist = part in {"order", "history"}
            for r in rows:
                name = TONGUES[r["language"]] if hist else "bilingual"
                pairs[r["arm"], r["selection"], name][r["family"]].append(r["grade"])
            views = table["counts"]["continued"]
            languages = TONGUES if hist else ("bilingual",)
            outcomes = {}
            for arm in WHICH:
                for view in views:
                    for lang in languages:
                        z = pairs[arm, view, lang]
                        assert len(z) == table["families"] and set(map(len, z.values())) == {2}
                        for col, summary in table["counts"][arm][view].items():
                            target = summary["both"][lang] if hist else summary["both"]
                            hits = {j: all(a[col] for a in tests) for j, tests in z.items()}
                            assert sum(hits.values()) == target["right"] and target["n"] == len(z)
                            checks += 1
                            if col == "main":
                                outcomes[arm, view, lang] = hits
            for lang in languages:

                def modified(view):
                    return outcomes["continued", view, lang]

                def parent(view):
                    return outcomes["prior", view, lang]

                for view, effect in table["delta"].items():
                    result = effect[lang] if hist else effect
                    bound = verify(modified(view), parent(view), result)
                    if subset == "all" and part == "history" and view == "consult":
                        pass_flags.extend((bound > 0, result["left"] >= 0.7))
                for arm, changes in table["versus_given"].items():
                    for view, contrast in changes.items():
                        verify(outcomes[arm, view, lang], outcomes[arm, "given", lang], contrast[lang])
                if subset == "all":
                    x = modified("moved" if part == "history" else "given" if hist else "consult")
                    y = (
                        modified("given")
                        if part == "history"
                        else parent("given" if hist else "consult")
                    )
                    pass_flags.append(20 * (sum(y.values()) - sum(x.values())) <= len(y))
    assert len(pass_flags) == 10
    return checks, intervals, all(pass_flags)


def replay(pin, freeze):
    cg = cpu()
    started = perf_counter()
    if not __debug__ or VERIFIED.exists() or not pin or sha(RESULT) != pin:
        raise ValueError("Require completed and authentic numerical release")
    result = read(RESULT)
    assert result["freeze"] == freeze and all(sha(k) == v for k, v in result["bindings"].items())
    _, ask, traces = native.verified(freeze)
    joint = sheets.language()[1]
    inputs = {k: tapes(k, result["replay"][k], ask, v, joint) for k, v in traces.items()}
    keys = checked_labels()
    all_rows = list(load_rows(LOCAL / "ledger.jsonl.gz", result["grades"]))
    seen = set()
    for row in all_rows:
        arm = row["arm"]
        i = row["question"]
        view = row["selection"]
        titles, map_reply, answers = inputs[arm]
        assert (arm, i, view) not in seen
        seen.add((arm, i, view))
        j = map_reply[i, view]
        assert j == row["reply"]
        inspect(row, titles[i], answers[j], keys)
    assert len(seen) == sum(len(m) for _, m, _ in inputs.values()) == len(all_rows) == result["n"]
    comparisons, ci, decision = check(all_rows, result["metrics"])
    assert decision == result["decision"]["eligible"]
    report = dict(
        result=pin,
        freeze=freeze,
        bindings={k: sha(k) for k in GRADED},
        logical=len(seen),
        paired_counts=comparisons,
        intervals=ci,
        eligible=decision,
        descriptive_only=True,
        titles=sum(len(v[0]) for v in inputs.values()),
        generated=sum(len(v[-1]) for v in inputs.values()),
        image_occurrences=sum(len(row["images"]) for _, _, a in inputs.values() for row in a.values()),
        cost=receipt(cg, started),
    )
    write(VERIFIED, report)
    print("checked", sha(VERIFIED), comparisons, ci, decision, report["cost"], flush=True)


if __name__ == "__main__":
    replay(*sys.argv[1:])
