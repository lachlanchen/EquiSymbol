"""Check the original lexical model and the new visual views on calibration inputs."""

import sys
import torch

from equisymbol.ink_translation import addresses as a
from . import book, study as s, course, initialize
from .study import c


@torch.no_grad()
def compare(d, source, prefix):
    import transformers as package
    from transformers import MarianConfig, MarianMTModel

    config = MarianConfig.from_dict(c.read(s.teacher("config.json")))
    config._attn_implementation = "eager"
    ref = MarianMTModel(config).eval().requires_grad_(False)
    data = initialize.weights()
    hf = ref.load_state_dict(data, strict=False)
    assert list(hf.unexpected_keys) == [] and list(hf.missing_keys) == [
        "lm_head.weight"
    ]
    ref.tie_weights()
    control = initialize.restore(d, original=True, state=data).eval()
    args = dict(
        input_ids=source,
        attention_mask=source.ne(65000).long(),
        decoder_input_ids=prefix,
        use_cache=False,
    )
    true = ref(**args)
    y, enc = control(source, prefix)
    diff = float((true.logits - y).abs().max())
    distance = float((true.encoder_last_hidden_state - enc).abs().max())
    assert torch.equal(y.argmax(-1), true.logits.argmax(-1))
    assert diff < 0.003 and distance < 0.001
    return dict(
        error=diff,
        encoding=distance,
        decisions=y.size(0) * y.size(1),
        trainables=sum(p.numel() for p in control.parameters()),
        toolkit=package.__version__,
    )


def checksum(model):
    from hashlib import sha256

    h = sha256()
    for name, w in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(memoryview(w.contiguous().detach().cpu().numpy()).cast("B"))
    return h.hexdigest()


@torch.no_grad()
def trace(d, records):
    n = len(records)
    assert n > 0
    src = torch.tensor(records["clean"].astype("int64"))
    src = src[:, : int(records["meta"][:, 0].max())]
    phrase = torch.tensor(records["reply"].astype("int64"))
    size = min(8, int(records["meta"][:, 2].min()))
    prefix = torch.cat([phrase.new_zeros(n, 1), phrase[:, : size - 1]], 1)
    old_src = torch.tensor(d["source"])[src]
    old_prefix = torch.tensor(d["target"])[prefix]
    old_prefix[old_prefix < 0] = d["source"][a.UNKNOWN]
    control = compare(d, old_src, old_prefix)
    model = initialize.restore(d).eval()
    anchor = initialize.restore(d, anchor=True)
    logits, h = model(src, prefix)
    mask = src.ne(0)[:, None, None, :]
    assert torch.equal(h, anchor(src, mask))
    # A supplied prefix and the incremental state must predict the same mark.
    slots = [{} for _ in model.decoder.layers]
    columns = []
    for i in range(size):
        out = model.decoder(prefix[:, i : i + 1], mask, h, slots, i)
        columns.append(model.logits(out))
    greedy = torch.cat(columns, dim=1)
    err = float((logits - greedy).abs().max())
    assert float(err) < 0.002 and torch.equal(
        logits[:, :, 1:].argmax(-1), greedy[:, :, 1:].argmax(-1)
    )
    ink = a.Surface(d["grid"])
    feedback = [ink.address(ink.mark(q)) for q in range(2, len(d["target"]))]
    assert feedback == list(range(2, len(d["target"])))

    def observe(x):
        return x.new_tensor(
            [[ink.address(ink.mark(k)) if k >= 2 else k] for k in x.flatten().tolist()]
        )

    pred = model.free(src, observe, limit=8)
    assert pred.shape[0] == n
    assert not (pred == a.START).any()
    return dict(
        reference=control,
        glyphs=pred.numel(),
        source_rows=n,
        checked_actions=len(feedback),
        incremental=err,
        new_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        frozen_anchor=sum(p.numel() for p in anchor.parameters()),
        initial=checksum(model),
        anchor=checksum(anchor),
        cache_decisions=size * n,
    )


def main(pin):
    torch.set_num_threads(1)
    t, b = s.begin(
        "parity",
        s.E / "model.py",
        s.R / "parity.py",
        s.R / "course.py",
        s.R / "initialize.py",
        s.R / "book.py",
        c.check(s.path("inputs"), pin),
    )
    views = s.read("inputs", pin)
    register = s.read("book", views["book"])
    doc = s.read("course", views["course"])
    table = c.read(s.file(register, book.FILE))
    q = c.read(s.file(doc, course.PARTS))["calibration"][:8]
    assert q == list(range(0, 8192, 1024))
    out = trace(table, course.open_data(doc)[q])
    print(out, flush=True)
    s.finish(
        "parity",
        t,
        b,
        inputs=pin,
        book=views["book"],
        course=views["course"],
        calibration=q,
        torch=torch.__version__,
        **out,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
