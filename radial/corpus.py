"""Document-isolated, full-alphabet CPython source dataset."""
import hashlib
import tarfile
from pathlib import Path, PurePosixPath

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

URL = "https://www.python.org/ftp/python/3.12.8/Python-3.12.8.tar.xz"
DIGEST = "c909157bb25ec114e5869124cc2a9c4a4d4c1e957ca4ff553f1edc692101154e"


def documents(archive):
    if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != DIGEST:
        raise ValueError("CPython source digest mismatch")
    result = {"train": [], "valid": [], "test": []}
    seen = set()
    with tarfile.open(archive) as data:
        for member in sorted(data, key=lambda m: m.name):
            path = PurePosixPath(member.name)
            if not member.isfile() or path.parts[:2] != ("Python-3.12.8", "Lib") or path.suffix != ".py":
                continue
            if {"test", "tests", "site-packages", "ensurepip"} & set(path.parts):
                continue
            raw = data.extractfile(member).read()
            digest = hashlib.sha256(raw).hexdigest()
            if len(raw) < 256 or digest in seen:
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            seen.add(digest)
            bucket = int(digest[:8], 16) % 100
            split = "train" if bucket < 80 else "valid" if bucket < 90 else "test"
            result[split].append((str(path), digest, text))
    return result


def fit_tokenizer(rows, vocab_size=2048):
    enc = Tokenizer(models.BPE())
    enc.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    enc.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    enc.train_from_iterator((text for _, _, text in rows), trainer=trainer)
    return enc
