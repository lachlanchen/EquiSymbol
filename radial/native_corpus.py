"""Build private next-token windows from local documents and pictured conversations."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from radial.native_glyph import EOS, image_tensor, prompt_ids


def file_sha(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def conversation(messages):
    if not isinstance(messages, list) or len(messages) < 2 or len(messages) % 2:
        raise ValueError("Use alternating user and assistant messages ending with an answer")
    turns = []
    for i, message in enumerate(messages):
        role = "assistant" if i % 2 else "user"
        if message["role"] != role or not isinstance(message["content"], str) or not message["content"].strip():
            raise ValueError("Each turn needs its speaker and nonempty content")
        turns.append((role, message["content"]))
    return turns


class Corpus:
    def __init__(self, source, directory, tokenizer, width):
        self.rows = []
        self.pictured = []
        self.plain = []
        self.groups = set()
        self.inputs = set()
        self.image_hashes = {}
        self.images = {}
        self.targets = 0
        token_file = directory / (source.stem + ".u16")
        offset = 0
        with source.open(encoding="utf-8") as lines, token_file.open("wb") as out:
            for line_no, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                group = rec.get("group")
                if group is not None:
                    self.groups.add(str(group))
                image_id = None
                if rec.get("image"):
                    path = (source.parent / rec["image"]).resolve()
                    if path not in self.image_hashes:
                        self.image_hashes[path] = file_sha(path)
                    image_id = self.image_hashes[path]
                    self.images[image_id] = path
                if "messages" in rec and "text" not in rec:
                    turns = conversation(rec["messages"])
                    context = prompt_ids(tokenizer, turns[:-1])
                    response = tokenizer.encode(turns[-1][1], add_special_tokens=False).ids + [EOS]
                    identity = json.dumps(turns[:-1], ensure_ascii=False, separators=(",", ":"))
                    chunk = max(1, width // 2)
                elif isinstance(rec.get("text"), str) and rec["text"].strip() and "messages" not in rec and image_id is None:
                    context = [EOS]
                    response = tokenizer.encode(rec["text"], add_special_tokens=False).ids + [EOS]
                    identity = rec["text"]
                    chunk = width
                else:
                    raise ValueError(f"Expected a document or conversation at {source}:{line_no}")
                normalized = " ".join(identity.casefold().split()) + "\x00" + (image_id or "")
                self.inputs.add(hashlib.sha256(normalized.encode()).digest())
                all_ids = context + response
                np.asarray(all_ids, dtype="<u2").tofile(out)
                for start in range(len(context), len(all_ids), chunk):
                    end = min(start + chunk, len(all_ids))
                    first = max(0, end - width - 1)
                    target_count = end - start
                    pool = self.plain if image_id is None else self.pictured
                    pool.append(len(self.rows))
                    self.rows.append((offset + first, start - first, target_count, image_id))
                    self.targets += target_count
                offset += len(all_ids)
        if not self.rows:
            raise ValueError(f"No training windows in {source}")
        self.tokens = np.memmap(token_file, mode="r", dtype="<u2")
        self.binding = {"jsonl": file_sha(source), "images": sorted(self.images),
                        "windows": len(self.rows), "target_tokens": self.targets}

    def batch(self, indices):
        entries = [self.rows[i] for i in indices]
        width = max(p+n-1 for _, p, n, _ in entries)
        x = torch.zeros((len(entries), width), dtype=torch.long)
        y = torch.full_like(x, -100)
        pictures = []
        for i, (offset, prompt, n, image) in enumerate(entries):
            ids = torch.tensor(self.tokens[offset:offset+prompt+n].astype(np.int64))
            x[i, :ids.numel()-1] = ids[:-1]
            y[i, prompt-1:prompt+n-1] = ids[prompt:]
            if image is not None:
                path = self.images[image]
                with Image.open(path) as picture:
                    pictures.append(image_tensor(picture))
        if pictures and len(pictures) != len(entries):
            raise ValueError("Batch contains a mixture of pictured and plain rows")
        return x, y, torch.stack(pictures) if pictures else None

    def sample(self, step, batch_size, seed):
        rng = np.random.default_rng(seed + step)
        index = int(rng.integers(len(self.rows)))
        pool = self.pictured if self.rows[index][-1] is not None else self.plain
        others = rng.integers(len(pool), size=batch_size-1)
        return self.batch([index, *(pool[int(i)] for i in others)])


def require_disjoint(train, validation):
    if train.groups & validation.groups or train.inputs & validation.inputs or train.images.keys() & validation.images.keys():
        raise ValueError("Training and validation share a group, input, or image")
