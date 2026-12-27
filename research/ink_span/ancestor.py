"""Language ancestor, projection check and language-only reference reading."""

import gc
import torch
from transformers import BertTokenizerFast, BertForQuestionAnswering, BertConfig
from equisymbol.ink_span import interval
from . import study as s, weights


def tokenizer():
    t = BertTokenizerFast(vocab_file=str(s.CARD / "vocab.txt"), do_lower_case=True)
    assert len(t) == 21128 and t.mask_token_id == 103
    return t


@torch.inference_mode()
def check():
    t, b = s.begin(
        "ancestor",
        s.R / "ancestor.py",
        s.R / "weights.py",
        s.S / "context.py",
        s.S / "interval.py",
    )
    state = weights.get()
    tok = tokenizer()
    ex = ["哪天开会？", "在什麼地方讀書？", "名字是 A1 還是 A2？"]
    ab = [
        "小林周三开会，周四去图书馆。",
        "放假後我們在河邊讀書，雨後去演戲。",
        "名字是 A1，介紹人在本地工作。",
    ]
    inputs = tok(ex, ab, padding=True, return_tensors="pt")
    cfg = BertConfig.from_pretrained(s.CARD, local_files_only=True)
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
    s.publish(
        "ancestor",
        t,
        b,
        card=s.CKIP,
        revision=s.VERSION,
        drift=drift,
        stock=footprint,
        full=weights.footprint(full),
        lengths=inputs.attention_mask.sum(1).tolist(),
        examples=list(zip(ex, ab)),
    )


class Plain:
    def __init__(self, net, words):
        self.net = net
        self.words = words
        self.tok = tokenizer()

    @torch.inference_mode()
    def read(self, p, q):
        first = self.tok(q, add_special_tokens=False)["input_ids"]
        text = self.tok(p, add_special_tokens=False, return_offsets_mapping=True)
        body, offsets = text["input_ids"], text["offset_mapping"]
        result = dict(p=len(body), q=len(first), status="abstain")
        if not body or not 0 < len(first) <= 128:
            return result
        windows = []
        for a, b in interval.windows(len(body), len(first)):
            words = [101, *first, 102, *body[a:b], 102]
            ids = torch.tensor(words, device=self.words.device)
            types = (torch.arange(len(ids), device=ids.device) >= len(first) + 2).long()
            _, z = self.net(self.words[ids][None], types[None])
            prob = z[0, len(first) + 2 : -1].cpu().numpy()
            windows.append((a, prob[:, 0], prob[:, 1]))
        i, j, score = interval.choose(windows)
        start, end = offsets[i][0], offsets[j - 1][1]
        assert 0 <= start < end <= len(p)
        return dict(
            result,
            status="complete",
            score=score,
            left=start,
            right=end,
            extent=[i, j],
            answer=p[start:end],
        )


if __name__ == "__main__":
    check()
