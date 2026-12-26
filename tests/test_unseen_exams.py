"""No publisher records or pretrained models."""

from types import SimpleNamespace
from itertools import product

from research.unseen_exams import reserve, recover


def test_occurrences_allow_the_second_match():
    for p, a, b in product(
        ("xy", "xyx", "xxxy", "yxxxyxx"), ("x", "xy", "xx", "y"), ("x", "xy", "xx", "y")
    ):
        if a in p and b in p:
            assert reserve.old.disjoint(
                reserve.locations(p, a), reserve.locations(p, b)
            ) == recover.separated(p, a, b)


def test_original_order_blocked_choices_and_shared_page(monkeypatch):
    p = "山路很长。上山看星星，下山看月亮。" + "一" * 48
    pairs = [
        ("以下哪个答案正确？", "山"),
        ("到了哪里？", "未提及"),
        ("之前的问题", "山"),
        ("上山看到了什么？", "星星"),
        ("能看到一颗什么？", "星"),
        ("下山看到了什么？", "月亮"),
    ]
    rows = [dict(answer=a, question=q) for q, a in pairs]
    source = [
        (str(i), "m", i, str(i), extra + p, rows) for i, extra in enumerate(["", "一"])
    ]
    gate = SimpleNamespace(overlaps=lambda x: False)
    samples, refs, counts = reserve.select(source, {"之前的问题"}, set(), gate)
    assert len(samples) == len(refs) == 1
    assert counts["documents"]["shared"] == 1
    assert [t["index"] for t in samples[0]["prompts"]] == [3, 5]
    assert all("answer" not in t for t in samples[0]["prompts"])
    assert [v[0]["text"] for v in refs[0]["gold"]] == ["星星", "月亮"]
    for t in samples[0]["prompts"]:
        assert t["hashes"] == recover.proofprint(p, t["question"])
    monkeypatch.setattr(
        recover.source, "corpus", lambda k: [] if k[0] == "d" else [([p], rows, "0")]
    )
    monkeypatch.setattr(recover, "fields", lambda: iter(["之前的问题"]))
    [check] = recover.recover(gate)
    assert [o[0] for o in check[-1]] == [3, 5]
    assert reserve.select(source, {"之前的问题"}, {"一" * 48}, gate)[0] == []


def test_three_methods_and_no_selection_on_exams():
    from research.unseen_exams import grade, recount, write
    from research.unseen_exams.study import c
    import pytest

    pages = [
        dict(
            index=i,
            id=str(i),
            genre="d" if i < 28 else "m",
            passage="北 山",
            prompts=[{"question": "方向？"}, {"question": "地形？"}],
        )
        for i in range(32)
    ]
    gold = [
        dict(
            genre=r["genre"],
            id=r["id"],
            gold=[
                [dict(text="北", start=0, stop=1)],
                [dict(text="山", start=2, stop=3)],
            ],
        )
        for r in pages
    ]
    assert len(list(write.queries(pages, "plane"))) == 576
    seq = list(write.queries(pages, "tilt"))
    assert len({write.address(t) for t in seq}) == 704
    labels = {(k, j): "北山"[j] for k in range(32) for j in (0, 1)}
    for r in seq:
        good = r["arm"] in ("tilt", "text") and r["view"] == "normal"
        r.update(
            stop="stop" if r["arm"] != "text" else "eos",
            answer=" " + labels[r["i"], r["q"]] if good else "无",
            clear=True,
            seconds=0.01,
            positions=128,
            steps=2,
        )

    def scores():
        grid = grade.table(pages, gold, seq)
        report = grade.panel(grid, list(range(32)), "tilt")
        other = {(x["i"], x["q"], x["arm"], x["face"], x["view"]): x for x in seq}
        assert recount.inspect(other, labels, "tilt", report, list(range(32))) == 8
        return report

    study = scores()
    assert study["passes_all"] and study["visual"]["tilt"]["all_four"] == 32
    assert study["visual"]["original"]["fixed_cells"]["repeated"] == 32
    for row in seq:
        if row["arm"] == "tilt" and row["view"] == "normal" and not row["q"]:
            row["stop"] = "cap" if row["i"] % 2 else c.STOP[0]
            row["clear"] = bool(row["i"] % 2)
    assert not scores()["passes_all"]
    with pytest.raises(ValueError):
        grade.table(pages, gold, seq + [seq[-1]])
    for bad in [dict(verified=False), dict(labels_read=True), dict(documents=15)]:
        with pytest.raises(ValueError):
            grade.legit(dict(verified=True, labels_read=False, documents=32) | bad)


def test_safe_local_reader_selection(tmp_path):
    from research.unseen_exams.study import c
    from equisymbol import paired_reader as x
    from safetensors.torch import save
    import torch
    import pytest

    state = {
        k: torch.ones(x.gain.WIDTH, dtype=torch.bfloat16)
        for k, _, _ in x.gain.address()
    }
    blob = save(state)
    f = tmp_path / "tilt.safetensors"
    f.write_bytes(blob)

    def stamp(stage, **details):
        p = tmp_path / (stage + ".json")
        p.write_bytes(c.orjson.dumps(dict(stage=stage, **details)))
        return c.sha(p)

    model = stamp(
        "fit",
        first_verified=True,
        gpu=dict(
            plane=x.reading_recipes.ROTATIONS["plane"],
            origin=x.reading_recipes.gain_release.ORIGIN,
        ),
        updates={"tilt": {"sha": c.digest(blob), "terminal": x.gain.identity(state)}},
    )
    case = stamp("sealed", fit=model, closed=True, labels_read=False)

    def choose(name, pass_ok):
        proof = stamp(
            "result",
            sealed=case,
            decision=dict(local=name, eligibility={name: dict(passed=pass_ok)}),
        )
        return stamp("recount", result=proof, passed=True, local=name)

    def load(secret):
        return x.Selection.load(secret, evidence=tmp_path, folder=tmp_path)

    assert load(choose("plane", False)).state is None
    with pytest.raises(ValueError):
        load(choose("tilt", False))
    pin = choose("tilt", True)
    r = load(pin)
    assert r.name == "tilt" and r.digest == c.sha(f)
    r.state[next(iter(state))].zero_()
    with pytest.raises(ValueError):
        r.read(None, None)
    f.write_bytes(blob + b".")
    with pytest.raises(ValueError):
        load(pin)
    with pytest.raises(ValueError):
        load("0" * 64)


def test_original_mark_path(tmp_path):
    from research.unseen_exams import seal, write
    from research.unseen_exams.study import c
    from zipfile import ZipFile
    import pytest

    home = c.BASE / "passage" / "first"
    if not home.is_dir():
        pytest.skip("optional field replay")
    r = c.read(home / "reply.json")
    r["layout"] = "provided"
    seq = dict(
        i=0,
        q=0,
        face="proportional",
        view="normal",
        arm=r["writer"],
        answer=r["text"],
        clear=True,
        stop=r["stop"],
        size=r["size"],
        steps=len(r["feedback"]),
        positions=r["positions"],
        files={k: r["files"][k] for k in write.PACK},
        report=r,
    )
    q = dict(hashes={"proportional": {"normal": [r["sheet"], r["shown"]]}})
    with ZipFile(tmp_path / "marks.zip", "w") as bundle:
        for k in write.PACK:
            bundle.write(home / k, write.address(seq) + "/" + k)
        seal.read_visual(bundle, seq, set(), q)
        with pytest.raises(AssertionError):
            seal.read_visual(bundle, dict(seq, answer="altered"), set(), q)


def test_typed_records_include_identical_prompt_and_only_terminal_eos():
    from research.unseen_exams import write, seal
    import pytest

    doc = dict(passage="水在石屋前流动。", prompts=[dict(question="哪里有水？")])
    tok = SimpleNamespace(
        apply_chat_template=lambda turns, **kwargs: "Q"
        + turns[0]["content"][0]["text"]
        + "A",
        encode=lambda text, **kwargs: list(map(ord, text)),
        decode=lambda words, **kwargs: "".join(map(chr, words)),
    )
    text = "石屋前"
    raw = write.command(doc, 0)
    expected = list(map(ord, "Q" + raw + "A"))
    end = 151645
    row = dict(
        input_ids=expected,
        positions=len(expected),
        steps=len(text) + 1,
        ids=list(map(ord, text)) + [end],
        stop="eos",
        q=0,
        answer=text,
        clear=True,
        size=len(text),
    )
    seal.read_typed(tok, doc, row, [end])
    with pytest.raises(AssertionError):
        seal.read_typed(tok, doc, dict(row, ids=[end, end]), [end])
