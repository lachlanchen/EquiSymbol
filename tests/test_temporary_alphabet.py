from types import SimpleNamespace
from dataclasses import replace
import torch
import pytest
from equisymbol.ink_translation.addresses import Surface, pixels
from equisymbol.following_ink import runs, model, write
from equisymbol.local_glyphs import simplex, symbols, message as m, pen
from equisymbol.paired_stream import PairedStrip
from radial.stream_folio import Folio, Glyph

A = runs.ALPHABET


def glyph(j, w=1):
    return Glyph(w, 2, j.to_bytes(4, "little") * (2 * w))


def system():
    ink = Surface.__new__(Surface)
    ink.picture = [glyph(j) for j in range(A)]
    ink.names = [chr(i + 30) for i in range(A)]
    ink.inverse = {pixels(x): i for i, x in enumerate(ink.picture[2:], 2)}
    ink.ascii = {pixels(ink.mark(i)): i + 30 for i in range(2, 97)}
    ink.destination = {chr(i + 30): i for i in range(2, 97)}
    reader = runs.English.__new__(runs.English)
    reader.size = A + 200
    reader.lookup = list(range(A, A + 128))
    reader.prefix = (A + 130,)
    reader.suffix = (A + 131, A + 132)
    reader.tokenizer = SimpleNamespace(
        encode=lambda s, **kw: SimpleNamespace(ids=list(s.encode("ascii")))
    )
    reader.spellings = [bytes([j]) for j in range(128)]
    reader.parts = [(max(0, j - 30),) for j in range(128)]
    torch.manual_seed(7)
    net = (
        model.Writer(model.Shape(reader.size, 24, 32, 2, 4, 2, 8, 12))
        .eval()
        .requires_grad_(False)
    )
    return ink, reader, net


def picture(ink, w):
    data = Folio(tuple(ink.mark(ord(x) - 30) if isinstance(x, str) else x for x in w))
    return PairedStrip(data, data)


def test_projection():
    _, _, base = system()
    tbl = [simplex.Tables.from_writer(base, k) for k in ("free", "frame")]
    assert [sum(v.numel() for v in a.parameters()) for a in tbl] == [392, 51]
    for k, rhs in zip(tbl[0](), tbl[1](), strict=True):
        torch.testing.assert_close(k, rhs, atol=0, rtol=0)
    frame = tbl[1].frame
    torch.testing.assert_close(frame @ frame.T, torch.eye(8) - 1 / 8)
    torch.testing.assert_close(torch.pdist(frame), torch.full((28,), 2**0.5))
    with pytest.raises(ValueError):
        simplex.project(torch.ones(8, 20))


def test_renaming_commutes_with_both_layers_and_repeats():
    ink, reader, base = system()
    a = m.Message.read(ink, reader, m.plain(ink, "Save %s as %d %s").eqr)
    obj = glyph(30020, 4)
    b = m.Message.read(
        ink, reader, picture(ink, [*"Save ", obj, *" as ", glyph(30019), " ", obj]).eqr
    )
    assert a.run == b.run and a.occurrence == b.occurrence == (0, 1, 0)
    assert len(a.objects) == 2
    assert a.run.keys.count(reader.size) == 2
    assert b.objects[0].original.cells == (obj,)
    assert a.objects[0].original.cells != b.objects[0].original.cells
    inv = symbols.localize("Save %s as %d %s")[-1]
    assert m.labels(ink, "%d %s {x}", inv) == (A + 1, 2, A, 2, *ink.chinese("{x}"), 1)
    ext = simplex.Tables.from_writer(base, "free")
    with torch.no_grad():
        ext.bias[0] = 250
        base.weight.bias.fill_(-100)
    first, second = pen.write(base, ext, ink, [a, b], limit=3)
    assert first.actions == second.actions == (A,) * 3
    assert first.lengths == (2,) * 3 and second.lengths == (1,) * 3
    assert first.stop == second.stop == "limit"
    assert PairedStrip.loads(second.packet).original.cells == (obj,) * 3
    with pytest.raises(ValueError):
        b.reopen(ink, second.packet, (2, 2))
    changed = pen.write(
        base,
        ext,
        ink,
        [b],
        limit=2,
        replace=lambda i, j, v: b.emit(ink, A + 1) if j == 0 else v,
    )[0]
    assert changed.actions == (A + 1, A) and changed.proposed == (A, A)


def test_named_fields_without_hidden_cues():
    ink, en, base = system()
    msg = m.Message.read(ink, en, m.plain(ink, "No field.").eqr)
    assert msg.run == en.encode(b"No field.")
    ext = simplex.Tables.from_writer(base, "frame")
    actual = pen.write(base, ext, ink, [msg], limit=3)[0]
    expected = write.write(base, ink, [msg.run], limit=3)[0]
    assert actual.packet == expected.packet and actual.actions == tuple(
        expected.actions
    )


def test_mixture_teacher_and_state():
    ink, en, base = system()
    x = m.Message.read(ink, en, m.plain(ink, "Keep %d and %s"))
    y = m.Message.read(ink, en, m.plain(ink, "Keep {x}"))
    extras = simplex.Tables.from_writer(base, "frame")
    active = simplex.Active(base, extras, torch.tensor([2, 1]))
    n = en.size
    items = [x, y]
    enc = [msg.run.keys + (n, 4) for msg in items]

    def pad(data):
        return torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(a) for a in data], batch_first=True
        )

    pos = [list(range(len(r) - 3, len(r))) for r in enc]
    teacher = active.teach(pad(enc), pad(m.run.addresses for m in items), pad(pos))
    page, result = write.prefills(active, [m.run for m in items])
    for j in range(3):
        torch.testing.assert_close(result.masses()[1][:, 0], teacher.masses()[1][:, j])
        if j < 2:
            page, result = write.append(active, page, torch.full((2, 1), [n, 4][j]))
    p = teacher.masses()[1]
    torch.testing.assert_close(p.sum(-1), torch.ones(2, 3))
    assert p[1, :, A:].count_nonzero() == 0 and p[0, :, A].min() > 0
    labels = torch.tensor([[A + 1, 4, 1], [A, 4, 1]])
    loss = teacher.nll(labels)[0]
    torch.testing.assert_close(
        loss, -p.gather(-1, (labels - 1).unsqueeze(-1)).log().mean()
    )
    loss.backward()
    assert all(x.grad is None for x in base.parameters())
    assert all(
        torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
        for x in extras.parameters()
    )


def test_shared_image_merged_by_visibility():
    ink, en, base = system()
    x = m.Message.read(ink, en, picture(ink, ["Q", ink.mark(100)]))
    same = list(pen.aliases(ink, [x]))
    assert same == [(0, 99, A - 1)]
    p = torch.zeros(1, 1, A + 7)
    p[:, :, 99], p[:, :, A - 1], p[:, :, 10] = 0.26, 0.29, 0.45
    q = pen.merge(p, same)
    torch.testing.assert_close(q.sum(), p.sum())
    assert q.argmax() + 1 == A
    assert not list(
        pen.aliases(
            ink,
            [
                replace(
                    x,
                    objects=(
                        PairedStrip(Folio((glyph(100000),)), x.objects[0].reading),
                    ),
                )
            ],
        )
    )


def test_field_boundary_escapes_and_count():
    assert symbols.names("%%s %d %2 %3$s %#x %% {} {Value} {dot.me} %%") == [
        "%d",
        "%2",
        "%3$s",
        "%#x",
        "{}",
        "{Value}",
        "{dot.me}",
    ]
    assert symbols.names("%%%% %% %%s") == []
    with pytest.raises(ValueError):
        symbols.localize(" ".join("{" + str(i) + "}" for i in range(9)))
    with pytest.raises(ValueError):
        symbols.localize("Q " + symbols.OPAQUE)


def test_grouped_teacher_feedback_and_frozen_base(tmp_path):
    from research.local_glyphs import course, fit
    from safetensors.torch import save_file

    ink, en, net = system()
    records = [
        {"source": "File %s.", "target": "<%s>"},
        {"source": "Add %s and %d", "target": "%d %s"},
    ]
    data = [course.convert(en, ink, r) for r in records]
    assert data[1].source[-3:] == (en.size + 1, 2, en.size)
    assert data[1].target == (A + 1, 2, A, 1)
    seq = list(course.sequence(data, True))
    assert seq == list(course.sequence(data, True))
    for epoch in range(3):
        assert sorted(j for a in seq if a["epoch"] == epoch for j in a["rows"]) == [
            0,
            1,
        ]
    initial = [x.clone() for x in net.parameters()]
    for name, tbl in fit.setup(net).items():
        old = fit.signature(tbl)
        op = fit.optimizer(tbl)
        for block in seq:
            inp = course.batch(data, block, "cpu")
            values = fit.step(net, tbl, op, inp, 1)
            assert torch.isfinite(values).all()
        assert fit.signature(tbl) != old
        assert all(
            torch.equal(p, z) for p, z in zip(net.parameters(), initial, strict=True)
        )
        f = tmp_path / (name + ".safetensors")
        save_file(tbl.state_dict(), str(f))
        assert fit.signature(fit.restore(net, name, f)) == fit.signature(tbl)


def test_five_formats_use_original_drawings_and_stop():
    from research.local_glyphs import pictures, grade, verify

    ink, en, base = system()
    names = [glyph(21000 + j) for j in range(16)]
    keys = {}

    def store(k, pkt):
        keys[k] = pkt
        return k

    text = "Give %s and {foo}. %s"
    ids = pictures.make(text, ink, en, names, store)
    assert len(set(keys)) == 3
    target = "{foo} %s"
    info = grade.terms(text, target, "drawn", [x.digest for x in names])
    assert info["repeated"] and info["expect"] != info["naive"]
    expected = [(x.digest, x.digest) for x in [names[1], names[0]]]
    assert expected == info["expect"]
    blob = keys[ids["drawn"]]
    msg = m.Message.read(ink, en, blob)
    pkt = picture(ink, [names[1], " ", names[0]])
    line = dict(system="frame", lengths=[1, 1, 1], actions=[A + 1, 2, A])
    display, unknown = verify.decoded(ink, msg, line, pkt.eqr)
    row = dict(display=display, hidden=unknown, packet="digest", stop="eos")
    result = grade.score(row, info, target)
    assert result["fields"] and result["exact"] and result["order"] == 1
    row["stop"] = "limit"
    assert not grade.score(row, info, target)["fields"]
    row.update(stop="eos", hidden=unknown[::-1])
    other = grade.score(row, info, target)
    assert other["multiset"] and not other["fields"] and not other["exact"]
    with pytest.raises(ValueError):
        verify.decoded(ink, msg, line, picture(ink, [names[7], " ", names[0]]).eqr)


def test_weight_by_sampled_software_families():
    from research.local_glyphs import grade

    def method(p):
        return dict.fromkeys(grade.FIELDS, p)

    trial = [
        dict(
            family=k,
            methods=dict(
                frame=method(1), free=method(1), frozen=method(float(k == "a"))
            ),
        )
        for k in "aaab"
    ]
    x = grade.compare(trial)
    assert x["free"]["fields"]["mean"] == 0
    v = x["frozen"]["fields"]
    assert v["mean"] == 0.25 and v["ci"] == [0, 1]


def test_audit_order_and_bootstrap_match():
    from research.local_glyphs import audit, grade
    from research.ink_translation.grade import measures

    fixture = "%s and %% %d, %s."
    expected = "有 %% %d / %s %s！"
    assert audit.carve(fixture, [], {})[0] == ["%s", "%d", "%s"]
    for method in ["", expected, fixture, "有 漢字", " 有 %% %d / %s %s!"]:
        assert audit.chrf(method, expected) == pytest.approx(
            measures(method, expected)["order"]
        )
    row = dict(
        group="turned",
        stop="eos",
        display="有 %% "
        + symbols.OPAQUE
        + " / "
        + symbols.OPAQUE
        + " "
        + symbols.OPAQUE
        + "！",
        hidden=[[v, v] for v in "cbc"],
    )
    shapes = list("abcdefgh")
    assert not audit.recount(row, fixture, expected, shapes)[1]
    row["hidden"][-1] = ["b", "b"]
    assert audit.recount(row, fixture, expected, shapes)[1] == 1

    def method(k):
        return dict(
            status="eos", drawings=0, wanted=0, **dict.fromkeys(grade.FIELDS, k)
        )

    trials = [
        dict(
            id=j,
            family=k,
            changed=False,
            repeated=True,
            distinct=1,
            recovered=True,
            methods=dict(
                frame=method(1), free=method(1), frozen=method(float(k == "a"))
            ),
        )
        for j, k in enumerate("aaab")
    ]
    panel = grade.panel(trials)
    vals = {
        (x["id"], k): [z["fields"]] * 5 for x in trials for k, z in x["methods"].items()
    }
    assert (
        audit.verify_group(4, list(range(4)), vals, dict(enumerate("aaab")), panel) == 0
    )


def test_optional_attachments_keep_pixels_and_refuse_unpaired_photos():
    from equisymbol.local_glyphs import desk

    ink, en, _ = system()
    a, b = glyph(21111, 3), glyph(21112, 5)
    ready = desk.attach(ink, "Run {2} then {1} {2}.", [a.original(), b.original()])
    msg = m.Message.read(ink, en, ready)
    assert msg.occurrence == (0, 1, 0)
    assert msg.objects[0].original.cells == (b,)
    assert msg.objects[1].original.cells == (a,)
    with pytest.raises(ValueError):
        desk.attach(ink, "Run {2}.", [b.original()])
    with pytest.raises(ValueError):
        desk.attach(ink, "Run.", [b.original()])
    with pytest.raises(ValueError):
        desk.attach(ink, "Run {1}.", [glyph(1, 513).original()])


@pytest.mark.parametrize("names", [[], ["quote"], ["page"], ["page", "quote"]])
def test_menu_coexists_with_historical_lookup(names):
    from equisymbol.local_glyphs.desk import ui
    import subprocess

    js = ui(names)
    assert b"const useLocal" in js and b"keepObjects" in js
    assert b"__ORDERS_ALLOWED__" not in js
    subprocess.run(["node", "--check", "-"], input=js, check=True)
