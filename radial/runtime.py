"""Load a verified radial model and sample bounded continuations."""
import argparse
import hashlib
import json
import secrets
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from .model import Model, SparseCounts

DEFAULT = Path(__file__).resolve().parents[1] / "model"
FILES = {"config.json", "tokenizer.json", "memory1.npz", "memory2.npz", "weights.safetensors"}
LIMIT = 128
MAX_PROMPT_BYTES = 16384


class Reader:
    def __init__(self, folder=DEFAULT, device="cpu"):
        folder = Path(folder)
        pins = json.loads((folder/"sha256.json").read_text())
        if set(pins) != FILES:
            raise ValueError("Model release is incomplete")
        for name, digest in pins.items():
            if hashlib.sha256((folder/name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Digest mismatch for {name}")
        self.release = pins["weights.safetensors"]
        self.device = torch.device(device)
        self.encoder = Tokenizer.from_file(str(folder/"tokenizer.json"))
        cfg = json.loads((folder/"config.json").read_text())
        self.boundary = cfg["boundary"]
        if cfg["format"] not in (1,2) or self.boundary != self.encoder.get_vocab_size() or cfg["size"] != self.boundary+1:
            raise ValueError("Incompatible tokenizer or model format")
        if cfg["format"]==2:
            from .lexical import LexicalRadial
            self.model=LexicalRadial(cfg["size"],cfg["groups"],cfg["prior"],cfg["width"],
                                     cfg["context"],cfg["layers"],cfg["rank"])
        else:
            self.model=Model(cfg["size"],cfg["groups"],np.empty((cfg["size"],0),np.float32),
                             cfg["prior"],cfg["width"],cfg["context"],cfg["layers"],"radial",True)
        self.model.load_state_dict(load_file(str(folder/"weights.safetensors")),strict=True)
        self.model.to(self.device).eval()
        self.tables = [SparseCounts.load(folder/f"memory{i}.npz") for i in (1,2)]

    @torch.inference_mode()
    def distribution(self, ids):
        """Exact next-token probabilities, including repeat-copy and both count tables."""
        if not ids:
            raise ValueError("A context symbol is required")
        x = torch.tensor([ids[-self.model.context:]], dtype=torch.long, device=self.device)
        hidden = self.model.hidden(x)
        base = self.model.gen_all(hidden[:, -1])
        addresses, gate = self.model.copy(hidden)
        copy = torch.zeros_like(base).scatter_add_(1, x, addresses[:, -1])
        prob = (1-gate[:, -1:])*base + gate[:, -1:]*copy
        keys = [ids[-1], ids[-2]*self.model.n+ids[-1] if len(ids)>1 else -1]
        rows = [table.row(key) for table, key in zip(self.tables,keys)]
        totals = torch.tensor([[c.sum() for _,c in rows]], device=self.device, dtype=hidden.dtype)
        weights = self.model.weights(hidden[:, -1], totals)[0]
        for (symbols, counts), weight in zip(rows,weights):
            if len(symbols):
                prob.mul_(1-weight)
                indices = torch.as_tensor(symbols,device=self.device)
                prob[0, indices] += weight * torch.as_tensor(counts/counts.sum(),device=self.device,dtype=prob.dtype)
        return ((1-self.model.eps)*prob[0] + self.model.eps/self.model.n)

    def suggestions(self, prompt, k=5):
        if not 1 <= k <= 32 or len(prompt.encode("utf-8")) > MAX_PROMPT_BYTES:
            raise ValueError("Invalid suggestion count or prompt length")
        ids = [self.boundary,*self.encoder.encode(prompt).ids]
        probs, tokens = self.distribution(ids).topk(k)
        return [{"id":idx,"text":self.encoder.decode([idx]) if idx!=self.boundary else "",
                 "eof":idx==self.boundary,"probability":prob}
                for idx,prob in zip(tokens.tolist(),probs.tolist())]

    @torch.inference_mode()
    def complete(self, prompt, max_new_tokens=32, seed=None):
        if not isinstance(prompt,str) or len(prompt.encode("utf-8")) > MAX_PROMPT_BYTES:
            raise ValueError("Prompt exceeds the UTF-8 input limit")
        if not 1 <= max_new_tokens <= LIMIT:
            raise ValueError(f"max_new_tokens must be in 1..{LIMIT}")
        seed = secrets.randbits(63) if seed is None else seed
        if not 0 <= seed < 2**63:
            raise ValueError("seed must be a nonnegative signed 64-bit integer")
        rng = torch.Generator(device=self.device).manual_seed(seed)
        encoded = [self.boundary, *self.encoder.encode(prompt).ids]
        history = encoded[-self.model.context:]
        tokens = []
        reason = "length"
        for _ in range(max_new_tokens):
            x = torch.tensor([history],device=self.device,dtype=torch.long)
            symbol = int(self.model.sample_next(x,self.tables,rng).item())
            if symbol == self.boundary:
                reason = "eof"
                break
            tokens.append(symbol)
            history = (history+[symbol])[-self.model.context:]
        return dict(text=self.encoder.decode(tokens),token_ids=tokens,finish_reason=reason,
                    seed=seed,prompt_tokens=len(encoded)-1,
                    dropped_context_tokens=max(0,len(encoded)-self.model.context),model_sha256=self.release)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt")
    p.add_argument("--model",type=Path,default=DEFAULT)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--max-new-tokens",type=int,default=32)
    p.add_argument("--seed",type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    try:
        print(json.dumps(Reader(args.model,args.device).complete(args.prompt,args.max_new_tokens,args.seed),ensure_ascii=False))
    except ValueError as error:
        sys.exit(str(error))


if __name__=="__main__":
    main()
