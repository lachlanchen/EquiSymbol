"""Recheck complete bilingual target bounds and sampled original OPUS records."""
import hashlib
import json
import sqlite3

import numpy as np

from radial.native_glyph import codec, prompt_ids
from research.native_parallel_data import DB, PUBLIC, WORK, prompt, read, sha, write


def verify():
    frozen = read(PUBLIC / "data.json")
    if sha(DB) != frozen["source"] or any(sha(WORK / f) != h for f, h in frozen["files"].items()):
        raise ValueError("Changed bilingual inputs")
    index = np.load(WORK / "index.npy", mmap_mode="r")
    tokens = np.memmap(WORK / "pairs.u16", dtype="<u2", mode="r")
    if len(index) != frozen["counts"]["retained"] or len(tokens) != frozen["packed_tokens"]:
        raise ValueError("Record count mismatch")
    off, pz, nz, pe, ne = index.T
    starts = np.r_[0, np.cumsum(pz+nz+pe+ne)]
    if not np.array_equal(off, starts[:-1]) or starts[-1] != len(tokens):
        raise ValueError("Offsets have gaps or overlaps")
    for first, prefix, reply in ((off, pz, nz), (off+pz+nz, pe, ne)):
        if (prefix+reply).max() > 257 or reply.min() <= 1:
            raise ValueError("Answer truncation or empty target")
        if not np.all(tokens[first] == 1) or not np.all(tokens[first+prefix+reply-1] == 2):
            raise ValueError("Missing role or EOS")
    # Choose source rows before examining packed outputs; look up full target sequences
    # rather than assuming filtered source indices are still original database indices.
    tok = codec()
    indices = np.random.default_rng(612129).choice(frozen["counts"]["original"], 64, replace=False)
    expected = {}
    with sqlite3.connect(f"file:{DB}?mode=ro&immutable=1",uri=True) as db:
        for i in sorted(map(int, indices)):
            (payload,) = db.execute("select payload from samples where domain='translation' and idx=?",(i,)).fetchone()
            row = json.loads(payload)
            en,zh = row["en"].strip(),row["zh"].strip()
            replies = [tok.encode(s,add_special_tokens=False).ids+[2] for s in (zh,en)]
            prompts = [prompt_ids(tok,[("user",prompt(s,lang))]) for s,lang in ((en,"zh"),(zh,"en"))]
            if any(len(p)+len(r)>257 for p,r in zip(prompts,replies)):
                continue
            parts = [prompts[0],replies[0],prompts[1],replies[1]]
            key = hashlib.sha256(np.asarray(replies[0],dtype="<u2").tobytes()).digest()
            expected.setdefault(key,[]).append((i,parts))
    hits = {}
    for row,(first,p,n,q,m) in enumerate(index):
        first,p,n,q,m = map(int,(first,p,n,q,m))
        key = hashlib.sha256(tokens[first+p:first+p+n].tobytes()).digest()
        for i,parts in expected.get(key,()):
            if [p,n,q,m] == list(map(len, parts)) and np.array_equal(
                tokens[first:first+p+n+q+m],np.concatenate(parts)
            ):
                if i in hits:
                    raise ValueError("A sampled pair occurred twice")
                hits[i] = row
    if len(hits) != sum(map(len,expected.values())):
        raise ValueError("A sampled complete original pair is missing")
    sums={"zh":int(nz.sum()),"en":int(ne.sum())}
    write(PUBLIC/"packing-check.json",dict(data=sha(PUBLIC/"data.json"),rows=len(index),
          contiguous_segments=len(index)*2,native_targets_including_eos=sums,
          source_rows_drawn=len(indices),source_rows_exact=len(hits),database_to_packed_rows=hits))
    print(len(index),sums,len(hits),flush=True)


if __name__ == "__main__":
    verify()
