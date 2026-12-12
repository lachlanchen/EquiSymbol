"""Build compact bilingual merges on a screened, training-only text sample."""
from collections import Counter
from pathlib import Path
import hashlib
import os
import json
import time

from tokenizers import Tokenizer, Regex, models, trainers, pre_tokenizers
import pyarrow.parquet as pq

from research.stream_corpora import DOWNLOAD,read,sha,write,ROOT,EVIDENCE
from research.stream_filter import content_key,split,FastReject,LOCK
from radial.stream_codec import StreamCodec,LIMIT,PATTERN,serialize

DEST=Path("models/glyph-stream/bytes.json")


def invert_bytes():
    # The tokenizer library's visible byte alphabet is a reversible permutation.
    visible=list(range(33,127))+list(range(161,173))+list(range(174,256))
    codes=visible+[n for n in range(256) if n not in visible]
    chars=visible+list(range(256,256+256-len(visible)))
    return {chr(x):i for x,i in zip(chars,codes)}


def sample(ledger):
    sources=read(DOWNLOAD/"plan.json")
    only=[(s,DOWNLOAD/s["key"]/s["name"]) for s in sources]
    groups=Counter()
    guard=FastReject()
    seen=set()
    def examples(path):
        if path.suffix==".jsonl":
            with path.open() as f:
                for line in f:
                    row=json.loads(line)
                    yield "\n".join(row[k] for k in ("instruction","input","output"))
        else:
            key="messages" if "instructions" in path.parts else "text"
            for batch in pq.ParquetFile(path).iter_batches(384,columns=[key],use_threads=False):
                for row in batch.to_pydict()[key]:
                    yield row if key=="text" else "\n".join(m["content"] for m in row)
    for spec,path in only:
        key=spec["key"]
        if key=="wiki":
            key="wiki-"+path.parent.name[-2:]
            cap=1_300_000 if key=="wiki-zh" else 4_500_000
        elif key=="cqia":
            cap=3_000_000
        elif key=="instructions" and path.parent.name=="smol-magpie-ultra" and "00000-of" in path.name:
            cap=9_000_000
        else:
            continue
        if sha(path)!=spec["sha256"]:
            raise ValueError(path)
        start=groups[key]
        ledger["files"][f'{spec["key"]}/{spec["name"]}']=spec["sha256"]
        for s in examples(path):
            if not s:
                continue
            s=s.strip()
            k=content_key(s)
            if split(k)!="fit" or k in seen or len(s)<100 or guard.check(s):
                continue
            seen.add(k)
            if len(s)>6000:
                s=s[:6000]
            groups[key]+=len(s)
            yield s
            if groups[key]-start>=cap:
                break
        print(key,groups[key],flush=True)
    ledger.update(counts=dict(groups),documents=len(seen))


def train():
    if DEST.exists():
        raise FileExistsError(DEST)
    ledger=dict(script=sha(Path(__file__)),stream_filter=sha("research/stream_filter.py"),
                codec=sha("radial/stream_codec.py"),reservation=sha(LOCK),files={})
    start=time.monotonic()
    rows=list(sample(ledger))
    model=Tokenizer(models.BPE())
    # Split at every Han character and decimal digit, preserving the exact byte stream.
    model.pre_tokenizer=pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PATTERN),behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)])
    trainer=trainers.BpeTrainer(vocab_size=LIMIT,min_frequency=3,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False,
                max_token_length=28)
    model.train_from_iterator(rows,trainer=trainer,length=len(rows))
    inv=invert_bytes()
    ranks={bytes(inv[c] for c in s):i for s,i in model.get_vocab().items()}
    codec=StreamCodec(ranks)
    numbers=Counter()
    for x in rows[::5]+["我在读㠭字，英文 read。🕊️🌱\n12:34\t\n","\x00\u0085𠮷 ","<|im_end|>"]:
        projected=codec.project(x)
        numbers["characters"]+=len(x)
        numbers["tokens"]+=len(projected.ids)
    for c in range(0x4e00,0xa000):
        numbers["single_han"]+=int(len(codec.encode(chr(c)))==1)
    numbers["byte_atoms"]=sum(len(k)==1 for k in ranks)
    if numbers["byte_atoms"]!=256:
        raise ValueError("Missing bytes")
    DEST.parent.mkdir(exist_ok=True,parents=True)
    DEST.write_bytes(serialize(codec.vocabulary))
    assert StreamCodec.load(DEST).sha==sha(DEST)
    ledger.update(vocab_size=len(ranks),check=dict(numbers),sha256=sha(DEST),seconds=time.monotonic()-start)
    write(EVIDENCE/"vocabulary.json",ledger)
    print("closed",numbers,ledger["sha256"],ledger["seconds"])


if __name__=="__main__":
    train()
