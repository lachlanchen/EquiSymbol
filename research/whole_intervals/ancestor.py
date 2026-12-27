"""Language ancestor, projection check and language-only reference reading."""

import gc
import torch
from transformers import BertTokenizerFast, BertForQuestionAnswering, BertConfig
from research.ink_span import weights
from . import study as w
from .study import s


def get():
    state = torch.load(
        w.ROOT / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    assert tuple(state["bert.embeddings.word_embeddings.weight"].shape) == (21128, 768)
    return state


def tokenizer():
    t = BertTokenizerFast(vocab_file=str(w.ROOT / "vocab.txt"), do_lower_case=True)
    assert len(t) == 21128 and t.mask_token_id == 103
    return t


@torch.inference_mode()
def check():
    t, b = w.begin(
        "ancestor",
        w.R / "ancestor.py",
        s.R / "weights.py",
        s.S / "context.py",
        s.S / "interval.py",
    )
    b.update(w.assets())
    state = get()
    tok = tokenizer()
    ex = ["哪天开会？", "在什麼地方讀書？", "名字是 A1 還是 A2？"]
    ab = [
        "小林周三开会，周四去图书馆。",
        "放假後我們在河邊讀書，雨後去演戲。",
        "名字是 A1，介紹人在本地工作。",
    ]
    inputs = tok(ex, ab, padding=True, return_tensors="pt")
    cfg = BertConfig.from_pretrained(w.ROOT, local_files_only=True)
    stock = BertForQuestionAnswering(cfg).eval()
    d = stock.load_state_dict(state, strict=False)
    assert not d.missing_keys and set(d.unexpected_keys) <= {
        "bert.embeddings.position_ids"
    }
    footprint = weights.footprint(stock)
    ref = stock(**inputs, output_hidden_states=True)
    del stock
    gc.collect()
    full = weights.context(state, range(12))
    h, z = full(
        state["bert.embeddings.word_embeddings.weight"][inputs.input_ids],
        inputs.token_type_ids,
        inputs.attention_mask.bool(),
    )
    drift = dict(
        hidden=(h - ref.hidden_states[-1]).abs().max().item(),
        first=(z[..., 0] - ref.start_logits).abs().max().item(),
        last=(z[..., 1] - ref.end_logits).abs().max().item(),
    )
    assert max(drift.values()) < 1e-4
    print("ancestor", drift, flush=True)
    w.emit(
        "ancestor",
        t,
        b,
        card=w.PERT,
        revision=w.RELEASE,
        drift=drift,
        stock=footprint,
        full=weights.footprint(full),
        lengths=inputs.attention_mask.sum(1).tolist(),
        examples=list(zip(ex, ab)),
    )


if __name__ == "__main__":
    check()
